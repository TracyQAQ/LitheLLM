"""
train_distill.py —— 基于 logits 的知识蒸馏训练（Logits-KD）

总损失 = alpha * CE + (1 - alpha) * T^2 * KL(teacher || student) [+ moe_aux_loss_coeff * aux_loss]

- 学生：支持 FSDP（激活重计算 + MoE wrap）/ DDP / 单卡；
- 教师：冻结权重，可选 FSDP 分片（教师较大时开启 --teacher_use_fsdp 1）；
- 数据：复用 SFTDataset（conversations jsonl），与 train_full_sft.py 完全同构；
- 断点续训：复用 lm_checkpoint + SkipBatchSampler，与其他训练脚本互通。
"""
import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import functools
import math
import time
import warnings

import torch
import torch.nn.functional as F
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer

from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    BackwardPrefetch,
    CPUOffload,
    StateDictType,
    FullStateDictConfig,
    FullOptimStateDictConfig,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from dataset.lm_dataset import SFTDataset
from trainer.trainer_utils import (
    get_lr,
    get_model_params,
    Logger,
    is_main_process,
    lm_checkpoint,
    init_distributed_mode,
    setup_seed,
    init_model,
    SkipBatchSampler,
    get_model_block_classes,
)

warnings.filterwarnings('ignore')


# ============================ 蒸馏核心 ============================
def _forward_kl(student_logits, teacher_logits, temperature=1.0):
    """
    Forward KL: KL(teacher || student)
    - 经典 Hinton KD，mode-covering：学生被迫覆盖教师的全部概率模式，输出偏平滑；
    - 训练最稳定，梯度方差小，是默认安全选项。
    - 与原实现逐行等价（回归测试基线）。
    """
    with torch.no_grad():
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    kl = F.kl_div(student_log_probs, teacher_probs, reduction='batchmean')
    return (temperature ** 2) * kl


def _reverse_kl(student_logits, teacher_logits, temperature=1.0):
    """
    Reverse KL: KL(student || teacher)
    - mode-seeking：学生只需聚焦教师的主要模式，不强制覆盖低概率尾巴；
    - GKD (Agarwal et al., 2024) 表明该方向对以"生成/采样"为最终用途的 LLM 更优；
    - 梯度机制：学生自信但教师不同意的 token 获得大梯度（抑制幻觉），
      师生已一致的 token 梯度趋近 0（不做无谓修正）。
    """
    with torch.no_grad():
        teacher_log_probs = F.log_softmax(teacher_logits / temperature, dim=-1)
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    student_probs = student_log_probs.exp()
    # KL(s||t) = Σ p_s·(log p_s − log p_t)
    # 数值安全：log_softmax 输出恒有限，p_s 下溢为 0 时贡献为 0*有限=0，无 nan 风险
    per_token_kl = (student_probs * (student_log_probs - teacher_log_probs)).sum(dim=-1)
    # per_token_kl 对 token 维求 mean 与 F.kl_div 的 batchmean 语义一致
    return (temperature ** 2) * per_token_kl.mean()


def _js_divergence(student_logits, teacher_logits, temperature=1.0):
    """
    JS 散度: JSD = 0.5·KL(t||m) + 0.5·KL(s||m)，m = 0.5·(t + s)
    - 对称、有界 [0, ln2]，兼具两种方向的性质，梯度有界更稳定；
    - m_logp 经由 s_logp 的梯度流是 JS 散度的精确梯度（m 同时依赖师生分布）。
    """
    t_logp = F.log_softmax(teacher_logits / temperature, dim=-1)
    s_logp = F.log_softmax(student_logits / temperature, dim=-1)
    t_prob = t_logp.exp().detach()   # 教师项权重（教师已冻结，本就无梯度）
    s_prob = s_logp.exp()            # 学生项权重（梯度来源之一）
    # log(0.5·(e^a+e^b)) = logaddexp(a,b) − log2，数值稳定；
    # 两端都下溢到 -inf 的位置经 clamp 后该项贡献趋近 0，全程无 0*inf=nan 风险
    floor = -1e4
    m_logp = torch.logaddexp(t_logp.clamp_min(floor), s_logp.clamp_min(floor)) - math.log(2.0)
    kl_tm = (t_prob * (t_logp - m_logp)).sum(dim=-1)
    kl_sm = (s_prob * (s_logp - m_logp)).sum(dim=-1)
    return (temperature ** 2) * (0.5 * kl_tm.mean() + 0.5 * kl_sm.mean())


def distillation_loss(student_logits, teacher_logits, temperature=1.0, divergence='forward'):
    """
    统一蒸馏损失入口，支持三种散度方向：
      forward: KL(teacher||student) —— 经典 KD，mode-covering，最稳
      reverse: KL(student||teacher) —— GKD 推荐，mode-seeking，利于生成质量
      js:      JS 散度             —— 对称有界折中
    所有实现：内部 fp32 计算、自动对齐师生词表、乘 T² 做梯度补偿（soft(z/T) 的
    梯度按 1/T² 衰减，该补偿对三种散度同样必要）。
    """
    if student_logits.size(0) == 0:
        return student_logits.sum() * 0.0

    # 词表对齐（师生词表大小可能不同）
    v = min(student_logits.size(-1), teacher_logits.size(-1))
    student_logits = student_logits[..., :v].float()
    teacher_logits = teacher_logits[..., :v].float()

    if divergence == 'forward':
        return _forward_kl(student_logits, teacher_logits, temperature)
    elif divergence == 'reverse':
        return _reverse_kl(student_logits, teacher_logits, temperature)
    elif divergence == 'js':
        return _js_divergence(student_logits, teacher_logits, temperature)
    else:
        raise ValueError(f"不支持的 kd_divergence: {divergence}，必须是 'forward' / 'reverse' / 'js'")



def detect_moe_model(model):
    """通用 MoE 架构检测（Qwen2/Qwen3-MoE、Mixtral、DeepSeek-MoE 等）。"""
    cfg = getattr(model, 'config', None)
    if cfg is None:
        return False
    if getattr(cfg, 'num_experts', None) or getattr(cfg, 'num_local_experts', None) \
            or getattr(cfg, 'n_routed_experts', None):
        return True
    model_type = str(getattr(cfg, 'model_type', '') or '').lower()
    return 'moe' in model_type


def init_teacher_model(model_name_or_path, device='cuda', dtype=torch.bfloat16, use_flash_attn=False):
    """加载教师模型（冻结用于蒸馏）。教师走 FSDP 时 device='cpu'，用 bf16 以减半 CPU 内存占用。"""
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if use_flash_attn:
        try:
            import flash_attn  # noqa: F401
            attn_impl = "flash_attention_2"
            Logger("Teacher: Using FlashAttention-2")
        except ImportError:
            Logger("Teacher: FlashAttention-2 not installed, fallback to SDPA", level="warn")
            attn_impl = "sdpa"
    else:
        attn_impl = "sdpa"

    teacher = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        dtype=dtype,
        trust_remote_code=True,
        attn_implementation=attn_impl,
        low_cpu_mem_usage=True,
    )
    get_model_params(teacher)
    return teacher.to(device), tokenizer


def dynamic_collate_fn(batch, pad_token_id, label_pad_id=-100):
    """动态 padding 到 batch 内最大长度，并生成 attention_mask"""
    input_ids = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    max_len = max(len(ids) for ids in input_ids)
    padded_input_ids = []
    padded_labels = []
    attention_masks = []
    for ids, labs in zip(input_ids, labels):
        pad_len = max_len - len(ids)
        padded_input_ids.append(torch.cat([ids, torch.full((pad_len,), pad_token_id, dtype=torch.long)]))
        padded_labels.append(torch.cat([labs, torch.full((pad_len,), label_pad_id, dtype=torch.long)]))
        attention_masks.append(
            torch.cat([torch.ones(len(ids), dtype=torch.long), torch.zeros(pad_len, dtype=torch.long)]))
    return torch.stack(padded_input_ids), torch.stack(padded_labels), torch.stack(attention_masks)


def train_epoch(epoch, loader, iters, args, model, optimizer, scaler, autocast_ctx, device_type, global_step,
                teacher_model=None, moe_fwd_kwargs=None, wandb=None, save_checkpoint_fn=None):
    """
    执行一个 Epoch 的蒸馏训练，返回更新后的 global_step。
    总损失 = alpha * CE + (1 - alpha) * KD (+ moe_aux_loss_coeff * aux_loss)
    """
    start_time = time.time()
    last_log_time = start_time
    warmup_steps = getattr(args, 'warmup_steps', 0)

    if moe_fwd_kwargs is None:
        moe_fwd_kwargs = {}

    # 使用 math.ceil 计算，包含 flush 产生的额外步数
    steps_per_epoch = math.ceil(iters / args.accumulation_steps)
    total_global_steps = args.epochs * steps_per_epoch

    # alpha=1 时退化为纯 SFT，跳过教师前向以节省算力
    use_teacher = teacher_model is not None and args.alpha < 1.0

    running_loss = 0.0
    running_ce = 0.0
    running_distill = 0.0
    running_aux = 0.0
    running_acc = 0.0
    log_micro_steps = 0
    last_log_step = global_step

    optimizer.zero_grad(set_to_none=True)

    for micro_step, (input_ids, labels, attention_mask) in enumerate(loader):
        input_ids = input_ids.to(args.device, non_blocking=True)
        labels = labels.to(args.device, non_blocking=True)
        attention_mask = attention_mask.to(args.device, non_blocking=True)

        # ---------- 1. 前向传播：学生 + 教师 ----------
        with autocast_ctx:
            # 学生前向（MoE 模型额外返回 aux_loss）
            student_outputs = model(input_ids, attention_mask=attention_mask,
                                    use_cache=False, **moe_fwd_kwargs)
            student_logits = student_outputs.logits[..., :-1, :].contiguous()

            # 教师前向（权重冻结，不建图）
            if use_teacher:
                with torch.no_grad():
                    teacher_logits = teacher_model(input_ids, attention_mask=attention_mask,
                                                   use_cache=False).logits[..., :-1, :].contiguous()

        # ---------- 2. Ground-Truth CE Loss（fp32 计算，与 HF 内部 loss 的 upcast 行为一致） ----------
        shift_labels = labels[..., 1:].contiguous()
        loss_mask_flat = (shift_labels != -100).reshape(-1).float()

        flat_student = student_logits.reshape(-1, student_logits.size(-1)).float()
        ce_loss_flat = F.cross_entropy(
            flat_student,
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction='none',
        )
        ce_loss = torch.sum(ce_loss_flat * loss_mask_flat) / (loss_mask_flat.sum() + 1e-8)

        # ---------- 3. Distillation Loss ----------
        if use_teacher:
            flat_teacher = teacher_logits.reshape(-1, teacher_logits.size(-1))
            if args.kd_on_all_tokens == 1:
                # 全序列蒸馏（含 prompt），但排除 padding 位置
                kd_mask = attention_mask[:, 1:].reshape(-1).bool()
            else:
                # 仅在 assistant 标签位置蒸馏（与 CE 监督范围对齐）
                kd_mask = loss_mask_flat == 1
            distill_loss = distillation_loss(
                flat_student[kd_mask],
                flat_teacher[kd_mask],
                temperature=args.temperature,
                divergence=args.kd_divergence,
            )
        else:
            distill_loss = torch.tensor(0.0, device=args.device)

        # ---------- 4. MoE 负载均衡辅助损失（可选） ----------
        aux_loss = getattr(student_outputs, 'aux_loss', None)
        current_aux = aux_loss.item() if isinstance(aux_loss, torch.Tensor) else 0.0

        # ---------- 5. 总损失 = alpha * CE + (1 - alpha) * KD (+ aux) ----------
        loss = args.alpha * ce_loss + (1 - args.alpha) * distill_loss
        if aux_loss is not None and args.moe_aux_loss_coeff > 0:
            loss = loss + args.moe_aux_loss_coeff * aux_loss

        # accuracy（仅在标签有效位置统计）
        preds = student_logits.argmax(dim=-1)
        mask = shift_labels != -100
        correct = (preds == shift_labels) & mask
        acc = correct.sum().float() / (mask.sum().float() + 1e-8)

        # ---------- 6. 反向传播 ----------
        scaled_loss = loss / args.accumulation_steps
        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        running_loss += loss.item()
        running_ce += ce_loss.item()
        running_distill += distill_loss.item()
        running_aux += current_aux
        running_acc += acc.item()
        log_micro_steps += 1

        # ---------- 7. 达到累积步数则更新参数 ----------
        is_accumulation_step = (micro_step + 1) % args.accumulation_steps == 0
        if is_accumulation_step:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            local_step = global_step % steps_per_epoch
            if local_step == 0:
                local_step = steps_per_epoch
            safe_step = min(global_step, total_global_steps)
            lr = get_lr(safe_step, total_global_steps, args.learning_rate, warmup_steps)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

            # 保证当前 Epoch 最后一步一定会被打印
            if local_step % args.log_interval == 0 or local_step == steps_per_epoch:
                time_since_last_log = time.time() - last_log_time
                last_log_time = time.time()
                steps_since_last_log = global_step - last_log_step
                last_log_step = global_step

                current_loss = running_loss / log_micro_steps
                current_ce = running_ce / log_micro_steps
                current_distill = running_distill / log_micro_steps
                current_aux = running_aux / log_micro_steps
                current_acc = running_acc / log_micro_steps
                current_lr = optimizer.param_groups[-1]['lr']

                steps_per_sec = steps_since_last_log / max(time_since_last_log, 1e-5)
                remaining_steps = max(0, total_global_steps - global_step)
                eta_min = (remaining_steps / steps_per_sec) / 60 if steps_per_sec > 0 else 0

                if is_main_process():
                    Logger(
                        f'Epoch:[{epoch + 1}/{args.epochs}] Step:[{local_step}/{steps_per_epoch}], '
                        f'loss: {current_loss:.4f}, ce: {current_ce:.4f}, distill: {current_distill:.4f}, '
                        f'aux: {current_aux:.4f}, acc: {current_acc:.4f}, '
                        f'lr: {current_lr:.8f}, eta: {eta_min:.1f}min'
                    )

                if wandb:
                    wandb.log({
                        "train/loss": current_loss,
                        "train/ce_loss": current_ce,
                        "train/distill_loss": current_distill,
                        "train/aux_loss": current_aux,
                        "train/accuracy": current_acc,
                        "train/learning_rate": current_lr,
                        "train/epoch": epoch + 1,
                        "train/local_step": local_step,
                    }, step=global_step)

                running_loss = 0.0
                running_ce = 0.0
                running_distill = 0.0
                running_aux = 0.0
                running_acc = 0.0
                log_micro_steps = 0

            if args.save_interval > 0 and local_step % args.save_interval == 0:
                model.eval()
                save_checkpoint_fn(epoch, global_step)
                model.train()

        # 清理显存
        del input_ids, labels, attention_mask
        del student_outputs, student_logits, shift_labels, loss_mask_flat, ce_loss_flat, ce_loss
        del flat_student, preds, mask, correct, acc
        del loss, scaled_loss, distill_loss
        if use_teacher:
            del teacher_logits, flat_teacher, kd_mask

    # ================= Epoch 结束后的兜底处理 =================
    remainder = len(loader) % args.accumulation_steps
    if remainder != 0:
        if is_main_process():
            Logger(f"Epoch {epoch + 1} end: Flushing {remainder} remaining accumulated gradients.")
        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1
        local_step = global_step % steps_per_epoch
        if local_step == 0:
            local_step = steps_per_epoch
        safe_step = min(global_step, total_global_steps)
        lr = get_lr(safe_step, total_global_steps, args.learning_rate, warmup_steps)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        time_since_last_log = time.time() - last_log_time
        steps_since_last_log = global_step - last_log_step
        steps_per_sec = steps_since_last_log / max(time_since_last_log, 1e-5)
        remaining_steps = max(0, total_global_steps - global_step)
        eta_min = (remaining_steps / steps_per_sec) / 60 if steps_per_sec > 0 else 0
        current_loss = running_loss / log_micro_steps if log_micro_steps > 0 else 0.0
        current_ce = running_ce / log_micro_steps if log_micro_steps > 0 else 0.0
        current_distill = running_distill / log_micro_steps if log_micro_steps > 0 else 0.0
        current_acc = running_acc / log_micro_steps if log_micro_steps > 0 else 0.0

        if is_main_process():
            Logger(
                f'Epoch:[{epoch + 1}/{args.epochs}] Step:[{local_step}/{steps_per_epoch}] (Flushing completed), '
                f'loss: {current_loss:.4f}, ce: {current_ce:.4f}, distill: {current_distill:.4f}, '
                f'acc: {current_acc:.4f}, lr: {optimizer.param_groups[-1]["lr"]:.8f}, eta: {eta_min:.1f}min'
            )
        if wandb and log_micro_steps > 0:
            wandb.log({
                "train/loss": current_loss,
                "train/ce_loss": current_ce,
                "train/distill_loss": current_distill,
                "train/accuracy": current_acc,
                "train/global_step": global_step,
            }, step=global_step)

    return global_step


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Qwen Logits-KD Distillation with FSDP (CUDA/NPU)")
    parser.add_argument("--save_dir", type=str, default="../out", help="学生模型保存目录")
    parser.add_argument('--save_weight', default='distill', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=2, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=1, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="初始学习率")
    parser.add_argument("--warmup_steps", type=int, default=100, help="学习率预热步数")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=8, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=4, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=5, help="日志打印间隔 (基于 global_step)")
    parser.add_argument("--save_interval", type=int, default=10, help="模型保存间隔 (基于 global_step)")
    parser.add_argument('--max_seq_len', default=2048, type=int, help="训练的最大截断长度")
    parser.add_argument("--data_path", type=str, default="../dataset/new_data.jsonl", help="SFT 格式数据路径")

    # ========== 蒸馏专属参数 ==========
    parser.add_argument('--model_name_or_path', default='../Qwen3.5-2B', type=str, help="学生模型（HF 格式路径）")
    parser.add_argument('--from_weight', default=None, type=str, help="学生模型初始化权重（通常传 SFT 产物 .pth）")
    parser.add_argument('--teacher_model_name_or_path', default='../Qwen3.5-9B', type=str,
                        help="教师模型路径（传 none 可禁用教师，退化为纯 SFT）")
    parser.add_argument('--teacher_use_fsdp', default=1, type=int, choices=[0, 1],
                        help="教师模型是否用 FSDP 分片（教师较大、每卡显存较小时设 1）")
    parser.add_argument('--alpha', default=0.5, type=float,
                        help="CE 损失权重，总损失=alpha*CE+(1-alpha)*KD；alpha=1 纯 SFT，alpha=0 纯 KD")
    parser.add_argument('--temperature', default=1.5, type=float, help="蒸馏温度（推荐 1.0~2.0）")
    parser.add_argument('--kd_divergence', default='js', choices=['forward', 'reverse', 'js'],
                        help="蒸馏散度方向: forward=KL(teacher||student) 经典KD; "
                             "reverse=KL(student||teacher) GKD mode-seeking; js=JS散度折中")
    parser.add_argument('--kd_on_all_tokens', default=0, type=int, choices=[0, 1],
                        help="1=对全序列(含prompt,排除padding)计算KD；0=仅对assistant标签位置计算KD")
    parser.add_argument('--moe_aux_loss_coeff', default=0.0, type=float,
                        help="MoE 负载均衡 aux_loss 系数（0=关闭；仅学生为 MoE 模型时生效）")

    # ========== 通用参数 ==========
    parser.add_argument('--from_resume', default=1, type=int, choices=[0, 1])
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="Qwen-Distill")
    parser.add_argument("--use_flash_attn", action="store_true")
    parser.add_argument("--use_fsdp", default=1, type=int, choices=[0, 1])
    parser.add_argument("--fsdp_sharding_strategy", type=str, default="full",
                        choices=["full", "shard_grad_op", "no_shard"])
    parser.add_argument("--fsdp_cpu_offload", action="store_true")
    parser.add_argument("--fsdp_backward_prefetch", type=str, default="backward_post",
                        choices=["backward_pre", "backward_post", "no_prefetch"])
    parser.add_argument("--system_prompt_file", type=str, default=None, help="系统提示词的 Markdown 文件路径")
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized():
        if torch.cuda.is_available():
            args.device = f"cuda:{local_rank}"
        elif hasattr(torch, 'npu') and torch.npu.is_available():
            args.device = f"npu:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))

    # ========== 2. 配置目录 ==========
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs('../checkpoints', exist_ok=True)

    # ========== 3. 设置混合精度 ==========
    if torch.cuda.is_available():
        device_type = "cuda"; amp_module = torch.cuda.amp
    elif hasattr(torch, 'npu') and torch.npu.is_available():
        device_type = "npu"; amp_module = torch.npu.amp
    else:
        device_type = "cpu"; amp_module = None
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = amp_module.autocast(dtype=dtype) if amp_module is not None else nullcontext()

    # ========== 4. 配 wandb + 断点检测 ==========
    wandb = None
    ckp_data = None
    if args.from_resume == 1:
        ckp_data = lm_checkpoint(action='load', save_dir='../checkpoints', weight_prefix=args.save_weight)
    if args.use_wandb and is_main_process():
        try:
            import swanlab as wandb
        except ImportError:
            import wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'allow' if wandb_id else None
        teacher_name = os.path.basename(args.teacher_model_name_or_path) if args.teacher_model_name_or_path else "none"
        wandb_run_name = (f"Qwen-Distill-S[{os.path.basename(args.model_name_or_path)}]"
                          f"-T[{teacher_name}]-alpha{args.alpha}-Temp{args.temperature}"
                          f"-Div-{args.kd_divergence}")
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)

    # ========== 5. 加载学生/教师模型 ==========
    use_fsdp = args.use_fsdp == 1 and dist.is_initialized()

    # 统一计算 device_id（学生/教师 FSDP 共用）
    if device_type == "cuda":
        device_id = torch.cuda.current_device()
    elif device_type == "npu":
        device_id = torch.npu.current_device()
    else:
        device_id = None

    # ------------------ 学生模型权重加载逻辑 ------------------
    weight_path = None
    if ckp_data:
        resume_weight_path = f'{args.save_dir}/{args.save_weight}.pth'
        if os.path.exists(resume_weight_path):
            weight_path = resume_weight_path
            if is_main_process():
                Logger(f"断点续训: 将从 {resume_weight_path} 恢复学生模型权重")
        else:
            if args.from_weight and os.path.exists(args.from_weight):
                weight_path = args.from_weight
                if is_main_process():
                    Logger(f"警告: 未找到蒸馏权重 {resume_weight_path}，将使用 --from_weight 指定的 {weight_path}")
            else:
                if is_main_process():
                    Logger("警告: 未找到任何可加载的权重，将使用原始预训练模型")
    else:
        if args.from_weight and os.path.exists(args.from_weight):
            weight_path = args.from_weight
            if is_main_process():
                Logger(f"加载外部权重: {weight_path}")
        else:
            if is_main_process():
                Logger("从头开始蒸馏（使用学生模型原始权重）")
    # ---------------------------------------------------------

    model, tokenizer = init_model(
        model_name_or_path=args.model_name_or_path,
        from_weight=weight_path,
        device=args.device if not use_fsdp else "cpu",
        use_flash_attn=args.use_flash_attn,
    )
    model.config.use_cache = False

    # ------------------ 教师模型加载 ------------------
    teacher_path = args.teacher_model_name_or_path
    if teacher_path is not None and str(teacher_path).strip().lower() in ("", "none", "null"):
        teacher_path = None

    teacher_model = None
    teacher_fsdp = False
    if teacher_path is not None:
        teacher_fsdp = args.teacher_use_fsdp == 1 and dist.is_initialized()
        if args.teacher_use_fsdp == 1 and not teacher_fsdp:
            Logger("[WARN] teacher_use_fsdp=1 但未启用分布式训练，教师模型将直接加载到设备上", level="warn")
        teacher_device = "cpu" if teacher_fsdp else args.device
        teacher_dtype = dtype if device_type in ("cuda", "npu") else torch.float32
        teacher_model, teacher_tokenizer = init_teacher_model(
            teacher_path, teacher_device, teacher_dtype, args.use_flash_attn
        )
        teacher_model.eval()
        teacher_model.requires_grad_(False)
        teacher_model.config.use_cache = False
        Logger(f"教师模型加载完成: {teacher_path}, device={teacher_device}, fsdp={teacher_fsdp}")

        # 蒸馏前置校验：师生必须共享同一 tokenizer（token 级 logits 对齐的前提）
        student_vocab = model.config.vocab_size
        teacher_vocab = teacher_model.config.vocab_size
        if student_vocab != teacher_vocab:
            Logger(f"[WARN] 师生词表大小不一致 (student={student_vocab}, teacher={teacher_vocab})，"
                   f"KD 将自动在公共前缀维度上计算", level="warn")
        try:
            if tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
                Logger("[WARN] 师生 tokenizer 词表不一致！logits 蒸馏要求两者共享同一 tokenizer，"
                       "请确认两个模型属于同一模型家族。", level="warn")
        except Exception:
            pass

    if teacher_model is not None and args.alpha >= 1.0:
        Logger("alpha >= 1.0：将跳过教师前向，本任务退化为纯 SFT 训练")
    if teacher_model is None and args.alpha < 1.0:
        Logger("[WARN] alpha < 1.0 但未提供教师模型，(1-alpha)*KD 项将为 0", level="warn")

    # 学生 MoE 检测：需要在 forward 时开启 output_router_logits 以拿到 aux_loss
    student_is_moe = detect_moe_model(model)
    moe_fwd_kwargs = {"output_router_logits": True} if student_is_moe else {}
    if student_is_moe:
        Logger(f"检测到学生模型为 MoE 架构，forward 将返回 aux_loss (moe_aux_loss_coeff={args.moe_aux_loss_coeff})")

    Logger(f"蒸馏配置: student={args.model_name_or_path}, teacher={teacher_path or '无'}, "
           f"alpha={args.alpha}, temperature={args.temperature}, "
           f"kd_divergence={args.kd_divergence}, kd_on_all_tokens={args.kd_on_all_tokens}")

    # ========== 读取 Markdown 系统提示词 ==========
    system_prompt_text = None
    if args.system_prompt_file and os.path.exists(args.system_prompt_file):
        with open(args.system_prompt_file, 'r', encoding='utf-8') as f:
            system_prompt_text = f.read().strip()
        if is_main_process():
            Logger(f"成功从 {args.system_prompt_file} 加载系统提示词")

    train_ds = SFTDataset(
        args.data_path,
        tokenizer,
        max_length=args.max_seq_len,
        system_prompt=system_prompt_text,
    )
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None

    # ========== 6. 从 ckp 恢复训练状态 (Optimizer/Scaler/Step) ==========
    start_epoch, global_step = 0, 0
    first_epoch_skip_micro = 0
    if ckp_data:
        start_epoch = ckp_data.get('epoch', 0)
        global_step = ckp_data.get('global_step', 0)
        if is_main_process():
            Logger(f"原始恢复状态: Epoch {start_epoch + 1}, Global Step {global_step}")

    # ========== 7. 学生模型 FSDP / DDP 包装 ==========
    if use_fsdp:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            checkpoint_wrapper,
            CheckpointImpl,
            apply_activation_checkpointing,
        )
        sharding_strategy = {
            "full": ShardingStrategy.FULL_SHARD,
            "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
            "no_shard": ShardingStrategy.NO_SHARD,
        }[args.fsdp_sharding_strategy]
        backward_prefetch = {
            "backward_pre": BackwardPrefetch.BACKWARD_PRE,
            "backward_post": BackwardPrefetch.BACKWARD_POST,
            "no_prefetch": None,
        }[args.fsdp_backward_prefetch]
        mp_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
        mixed_precision = MixedPrecision(
            param_dtype=mp_dtype,
            reduce_dtype=mp_dtype,
            buffer_dtype=mp_dtype,
        )
        cpu_offload = CPUOffload(offload_params=True) if args.fsdp_cpu_offload else None
        fsdp_kwargs = dict(
            sharding_strategy=sharding_strategy,
            mixed_precision=mixed_precision,
            cpu_offload=cpu_offload,
            backward_prefetch=backward_prefetch,
            device_id=device_id,
            sync_module_states=True,
            use_orig_params=True,
            limit_all_gathers=True,
        )

        # 1. 获取 DecoderLayer 和 MoE Block 类
        decoder_layer_cls, moe_block_cls = get_model_block_classes(model)
        Logger(f"Detected decoder layer class: {decoder_layer_cls.__name__}")
        if moe_block_cls:
            Logger(f"Detected MoE block class: {moe_block_cls.__name__}")

        # 2. Activation Checkpointing
        check_fn = lambda submodule: isinstance(submodule, decoder_layer_cls)
        apply_activation_checkpointing(
            model,
            checkpoint_wrapper_fn=functools.partial(
                checkpoint_wrapper,
                checkpoint_impl=CheckpointImpl.NO_REENTRANT,
            ),
            check_fn=check_fn,
        )
        Logger("Activation checkpointing applied (BEFORE FSDP wrapping)")

        # 3. FSDP Auto Wrap Policy（含 MoE Block）
        transformer_wrap_classes = {decoder_layer_cls}
        if moe_block_cls:
            transformer_wrap_classes.add(moe_block_cls)
        auto_wrap_policy = functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=transformer_wrap_classes,
        )
        Logger(f"FSDP auto wrap policy classes: {[cls.__name__ for cls in transformer_wrap_classes]}")

        # 4. 应用 FSDP
        model = FSDP(model, auto_wrap_policy=auto_wrap_policy, **fsdp_kwargs)
        Logger("FSDP wrapping completed with auto_wrap_policy")
        if is_main_process():
            total_params = sum(p.numel() for p in model.parameters()) / 1e9
            Logger(f"FSDP model total params: {total_params:.3f}B")
    elif dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])
        Logger("Using DDP (FSDP disabled)")

    # ========== 教师模型 FSDP 分片（可选，冻结权重、纯推理分片，无激活重计算/无 CPU offload） ==========
    if teacher_fsdp:
        t_decoder_layer_cls, t_moe_block_cls = get_model_block_classes(teacher_model)
        t_wrap_classes = {t_decoder_layer_cls}
        if t_moe_block_cls:
            t_wrap_classes.add(t_moe_block_cls)
        t_auto_wrap_policy = functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=t_wrap_classes,
        )
        t_mp_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
        teacher_fsdp_kwargs = dict(
            sharding_strategy={
                "full": ShardingStrategy.FULL_SHARD,
                "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
                "no_shard": ShardingStrategy.NO_SHARD,
            }[args.fsdp_sharding_strategy],
            mixed_precision=MixedPrecision(param_dtype=t_mp_dtype, reduce_dtype=t_mp_dtype, buffer_dtype=t_mp_dtype),
            device_id=device_id,
            sync_module_states=True,
            use_orig_params=True,
            limit_all_gathers=True,
        )
        teacher_model = FSDP(teacher_model, auto_wrap_policy=t_auto_wrap_policy, **teacher_fsdp_kwargs)
        Logger("Teacher FSDP wrapping done (frozen weights, inference-only sharding)")

    # ========== 8. 创建优化器和 Scaler ==========
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler_enabled = (args.dtype == 'float16' and device_type == 'cuda')
    if device_type == "cuda":
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)
    elif device_type == "npu":
        scaler = torch.npu.amp.GradScaler(enabled=False)
    else:
        scaler = None

    # 恢复优化器和 scaler 状态（如果存在）
    if ckp_data and 'optimizer' in ckp_data and ckp_data['optimizer'] is not None:
        if isinstance(model, FSDP):
            load_optim_policy = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, None, load_optim_policy):
                optim_state = FSDP.optim_state_dict_to_load(model, optimizer, ckp_data['optimizer'])
            optimizer.load_state_dict(optim_state)
            Logger("FSDP mode: optimizer state loaded successfully via FSDP.optim_state_dict_to_load")
        else:
            optimizer.load_state_dict(ckp_data['optimizer'])
    if ckp_data and 'scaler' in ckp_data and scaler is not None and ckp_data['scaler'] is not None:
        scaler.load_state_dict(ckp_data['scaler'])

    # ========== 9. 定义 checkpoint 保存函数 ==========
    def save_fsdp_checkpoint(epoch, current_global_step, is_epoch_end=False):
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
            model_state = model.state_dict()
            if is_main_process():
                save_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
                model_state = {k: v.to(save_dtype).cpu() for k, v in model_state.items()}
                model_ckp = f'{args.save_dir}/{args.save_weight}.pth'
                torch.save(model_state, model_ckp)
                Logger(f"成功保存模型权重至 {model_ckp}")
            del model_state
        wandb_id = None
        if wandb:
            if hasattr(wandb, 'get_run'):
                run = wandb.get_run()
                wandb_id = getattr(run, 'id', None) if run else None
            else:
                wandb_id = getattr(wandb, 'id', None)
        lm_checkpoint(
            action='save',
            optimizer=None,  # 不保存 optimizer 状态
            epoch=epoch,
            global_step=current_global_step,
            wandb=wandb,
            scaler=scaler if scaler_enabled else None,
            save_dir='../checkpoints',
            weight_prefix=args.save_weight,
            wandb_id=wandb_id,
        )
        if dist.is_initialized():
            dist.barrier()
        if device_type == "cuda":
            torch.cuda.empty_cache()
        elif device_type == "npu":
            torch.npu.empty_cache()

    def save_ddp_checkpoint(epoch, current_global_step, is_epoch_end=False):
        if not is_main_process():
            return
        ckp = f'{args.save_dir}/{args.save_weight}.pth'
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        raw_model = getattr(raw_model, '_orig_mod', raw_model)
        state_dict = raw_model.state_dict()
        save_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
        torch.save({k: v.to(save_dtype).cpu() for k, v in state_dict.items()}, ckp)
        Logger(f"成功保存模型权重至 {ckp}")
        del state_dict
        lm_checkpoint(
            action='save',
            optimizer=optimizer,
            epoch=epoch,
            global_step=current_global_step,
            wandb=wandb,
            scaler=scaler if scaler_enabled else None,
            save_dir='../checkpoints',
            weight_prefix=args.save_weight,
        )
        if device_type == "cuda":
            torch.cuda.empty_cache()
        elif device_type == "npu":
            torch.npu.empty_cache()

    save_checkpoint_fn = save_fsdp_checkpoint if use_fsdp else save_ddp_checkpoint

    # ========== 10. 训练循环 ==========
    if dist.is_initialized() and train_sampler:
        iters_per_epoch = math.ceil(len(train_sampler) / args.batch_size)
    else:
        iters_per_epoch = math.ceil(len(train_ds) / args.batch_size)
    steps_per_epoch = math.ceil(iters_per_epoch / args.accumulation_steps)

    if ckp_data is not None and global_step > 0:
        completed_epochs = global_step // steps_per_epoch
        remain_global_steps = global_step % steps_per_epoch
        start_epoch = completed_epochs
        first_epoch_skip_micro = remain_global_steps * args.accumulation_steps
        if is_main_process():
            Logger(
                f"调整后：start_epoch={start_epoch + 1}, global_step={global_step}, 跳过micro步数={first_epoch_skip_micro}")
    else:
        start_epoch = 0
        first_epoch_skip_micro = 0

    Logger("Starting distillation training...")
    for epoch in range(start_epoch, args.epochs):
        if train_sampler:
            train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch)
        skip_micro_steps = first_epoch_skip_micro if epoch == start_epoch else 0
        if skip_micro_steps >= iters_per_epoch:
            if is_main_process():
                Logger(f"警告: skip_micro_steps ({skip_micro_steps}) >= iters_per_epoch ({iters_per_epoch})，强制设为 0")
            skip_micro_steps = 0
        batch_sampler = SkipBatchSampler(train_sampler or list(range(len(train_ds))), args.batch_size, skip_micro_steps)
        my_collate = functools.partial(dynamic_collate_fn, pad_token_id=tokenizer.pad_token_id)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers,
                            pin_memory=True, collate_fn=my_collate)
        if skip_micro_steps > 0 and is_main_process():
            Logger(
                f'Epoch [{epoch + 1}/{args.epochs}]: 断点续训，跳过前 {skip_micro_steps} 个 micro-steps，从 global_step {global_step + 1} 继续')

        global_step = train_epoch(
            epoch, loader, iters_per_epoch, args, model, optimizer, scaler, autocast_ctx, device_type,
            global_step=global_step,
            teacher_model=teacher_model,
            moe_fwd_kwargs=moe_fwd_kwargs,
            wandb=wandb,
            save_checkpoint_fn=save_checkpoint_fn,
        )

        # Epoch 结束时保存一次 (如果 save_interval 没触发)
        if args.save_interval <= 0 or global_step % args.save_interval != 0:
            save_checkpoint_fn(epoch, global_step, is_epoch_end=True)

    # ========== 11. 清理 ==========
    if dist.is_initialized():
        dist.destroy_process_group()
