# 檔案：scripts/txt2img.py (完整修正版 - 里程碑 2 v21 - RS errors=raise)

import sys
sys.path.append('..')
import argparse, os, traceback # 添加 traceback
import torch
import numpy as np
from omegaconf import OmegaConf
from torch import autocast
from contextlib import nullcontext
from pytorch_lightning import seed_everything
from ldm.util import instantiate_from_config
from ldm.models.diffusion.dpm_solver import DPMSolverSampler
from tqdm import tqdm
from scripts.utils import gray_code
import robust_eval
import mapping_module

# <--- MODIFICATION START: 導入 Galois (Reed-Solomon) 和數學庫 ---
try:
    import galois
    print(f"Galois library version: {galois.__version__}") # 打印版本號
    GF = galois.GF(2**8) # 提前定義 GF 域
except ImportError:
    print("錯誤：找不到 galois 庫。請先安裝： pip install galois")
    sys.exit(1)
except AttributeError:
    GF = galois.GF(2**8)
    print("Galois library loaded (version unknown).")
import math
# <--- MODIFICATION END ---


def cal_acc(input, gt, gray_list, bits):
    # (保持 v20 的 cal_acc 邏輯 - 主要用於 debug 原始錯誤率)
    try:
        input_int = input.astype(np.int32); gt_int = gt.astype(np.int32)
        if not isinstance(gray_list, (list, np.ndarray)) or len(gray_list) == 0: return 0.0
        max_gray_idx = len(gray_list) - 1
        if np.any(input_int < 0) or np.any(input_int > max_gray_idx) or \
           np.any(gt_int < 0) or np.any(gt_int > max_gray_idx): return 0.0
        if not all(isinstance(item, str) for item in gray_list): return 0.0
        trans_fn = np.frompyfunc(lambda x: int(gray_list[x], 2), 1, 1)
        count_fn = np.frompyfunc(lambda x: bin(int(x)).count('1'), 1, 1)
        a1 = trans_fn(np.clip(input_int, 0, max_gray_idx))
        a2 = trans_fn(np.clip(gt_int, 0, max_gray_idx))
        result = a1 ^ a2
        result_counted = count_fn(result).flatten()
        shape = len(result_counted); count = sum(result_counted)
        if shape * bits == 0: return 1.0
        denominator = int(shape) * bits
        if denominator == 0: return 1.0
        acc = 1 - count / denominator
        return max(0.0, min(1.0, acc))
    except Exception as e: print(f"警告: cal_acc 發生錯誤: {e}"); return 0.0


def load_model_from_config(config, ckpt, gpu, verbose=False):
    print(f"Loading model from {ckpt}")
    # --- (保持 v20 的 fallback 邏जिक) ---
    try:
        pl_sd = torch.load(ckpt, map_location=gpu, weights_only=True)
        print("模型成功以 weights_only=True 加載。")
    except Exception as e1:
        print(f"警告: 以 weights_only=True 加載失敗 ({type(e1).__name__}: {e1})，嘗試以 weights_only=False 加載。")
        try:
            pl_sd = torch.load(ckpt, map_location=gpu, weights_only=False); print("模型成功以 weights_only=False 加載。")
        except Exception as e2: print(f"錯誤: 無法加載模型文件 {ckpt}。錯誤訊息: {e2}"); raise
    # --- (保持 v20 的 sd 提取邏輯) ---
    if isinstance(pl_sd, dict) and "global_step" in pl_sd: print(f"Global Step: {pl_sd['global_step']}")
    if isinstance(pl_sd, dict) and "state_dict" in pl_sd: sd = pl_sd["state_dict"]
    elif isinstance(pl_sd, dict): sd = pl_sd
    else: print(f"錯誤：無法從加載的 ckpt 文件中提取 state_dict。"); raise TypeError("無法識別 checkpoint 格式")
    model = instantiate_from_config(config.model)
    m, u = model.load_state_dict(sd, strict=False)
    if len(m) > 0 and verbose: print("missing keys:", m)
    if len(u) > 0 and verbose: print("unexpected keys:", u)
    model.eval(); return model


def load_model_and_get_prompt_embedding(model, opt, prompts):
    # --- (保持 v20 邏輯) ---
    if opt.scale != 1.0: uc = model.get_learned_conditioning(opt.n_samples * [""])
    else: uc = None
    if isinstance(prompts, str): prompts = [prompts]
    if not prompts: raise ValueError("Prompts list cannot be empty.")
    try: c = model.get_learned_conditioning(prompts)
    except Exception as e: print(f"錯誤: get_learned_conditioning 失敗 for prompts: {prompts}"); raise e
    return c, uc


def main():
    parser = argparse.ArgumentParser()
    # --- (保持 v20 的 argparse 定義) ---
    parser.add_argument( "--prompt", type=str, nargs="?", default="a photo", help="the prompt to render")
    parser.add_argument( "--outdir", type=str, nargs="?", help="dir to write results to", default="./outputs")
    parser.add_argument( "--dpm_steps", type=int, default=20, help="number of sampling steps")
    parser.add_argument( "--dpm_gen_steps", type=int, default=20, help="number of generation steps")
    parser.add_argument( "--dpm_inv_steps", type=int, default=20, help="number of inversion steps")
    parser.add_argument( "--ddim_eta", type=float, default=0.0, help="ddim eta")
    parser.add_argument( "--C", type=int, default=4, help="latent channels")
    parser.add_argument( "--f", type=int, default=8, help="downsampling factor")
    parser.add_argument( "--n_samples", type=int, default=1, help="batch size")
    parser.add_argument( "--scale", type=float, default=5.0, help="guidance scale")
    parser.add_argument( "--config", type=str, required=True, help="path to config which constructs model")
    parser.add_argument( "--ckpt", type=str, required=True, help="path to checkpoint of model")
    parser.add_argument( "--seed", type=int, default=None, help="random seed, default is None")
    parser.add_argument( "--precision", type=str, choices=["full", "autocast"], default="autocast", help="precision")
    parser.add_argument( "--dpm_order", type=int, choices=[1, 2, 3], default=2, help="dpm solver order")
    parser.add_argument( "--gpu", type=str, default='cuda:0', help="gpu device")
    parser.add_argument( "--test_prompts", type=str, required=True, help="path to the prompts text file")
    parser.add_argument( "--attack_layer", type=str, default='storage', help="which attack")
    parser.add_argument( "--attack_factor", type=float, default=0.01, help="attack strength")
    parser.add_argument( "--bit_num", type=int, default=1, help="bit nums per element")
    parser.add_argument( "--mapping_func", type=str, default='ours_mapping', help="mapping module")
    parser.add_argument( "--num_test_prompts", type=int, default=100, help="Number of prompts to process (-1 for all)")

    opt = parser.parse_args()
    # --- (保持 v20 的 seed_everything 邏輯) ---
    if opt.seed is not None: print(f"Using seed: {opt.seed}"); seed_everything(opt.seed)
    else: print("Using random seed.")

    device = torch.device(opt.gpu) if torch.cuda.is_available() else torch.device("cpu")
    print(f"Using device: {device}")
    print(f"DPM steps: {opt.dpm_steps}")
    os.makedirs(opt.outdir, exist_ok=True)
    outpath = opt.outdir

    attack_type = opt.attack_layer
    attack_factor = opt.attack_factor
    mapping_type = opt.mapping_func
    print(f'Testing attack: {attack_type} with factor: {attack_factor}')
    # --- (保持 v20 的 attack_func 獲取邏जिक) ---
    if attack_type == 'none':
        def none_attack(x, factor, tmp_image_name): return x
        attack_func = none_attack
    else:
        try: attack_func = getattr(robust_eval, attack_type)
        except AttributeError: print(f"錯誤：在 robust_eval.py 中找不到名為 '{attack_type}' 的攻擊函數。"); return

    base_count = len(os.listdir(outpath))
    attack_suffix = str(attack_factor).replace('.', '')
    tmp_image_name = outpath + '/tmp_%03d' % (base_count) + f'_{attack_type}_{attack_suffix}'

    bits = opt.bit_num
    if bits <= 0: print("錯誤: bit_num 必須大於 0"); return
    try: gray_list = gray_code(bits); print(f"Generated gray_list for bits={bits}: {gray_list}")
    except Exception as e: print(f"錯誤: 生成 gray_code 失敗: {e}"); return
    try: mapping_func = getattr(mapping_module, mapping_type)(bits=bits)
    except AttributeError: print(f"錯誤: 找不到映射函數 '{mapping_type}'。"); return
    except Exception as e: print(f"錯誤: 初始化映射函數 '{mapping_type}' 失敗: {e}"); return

    config = OmegaConf.load(opt.config)
    model = load_model_from_config(config, opt.ckpt, opt.gpu)
    model = model.to(device)
    sampler = DPMSolverSampler(model)

    precision_scope = autocast if opt.precision == "autocast" else nullcontext

    prompt_path = opt.test_prompts
    try:
        with open(prompt_path, 'r') as f: prompts = [i.strip() for i in f.readlines() if i.strip()]
        if not prompts: print(f"錯誤：提示詞文件 {prompt_path} 為空或格式不正確。"); return
        print(f"Loaded {len(prompts)} prompts from {prompt_path}")
    except FileNotFoundError: print(f"錯誤：找不到提示詞文件 {prompt_path}"); return

    batch_size = opt.n_samples
    width = 512
    height = 512
    acc_records = [] # 儲存每個 prompt 的最終準確率 (1.0 或 0.0)
    raw_acc_records = [] # 儲存原始準確率

    # <--- (保持 v20 的 RS 初始化邏輯) ---
    RS_N = 255; RS_K = 167
    try:
        # GF 已在頂部定義
        rs = galois.ReedSolomon(RS_N, RS_K, field=GF)
        ecc_bytes_per_chunk = rs.n - rs.k; data_bytes_per_chunk = rs.k
        total_bytes_per_chunk = rs.n; correction_capacity_bytes = rs.t
        if rs.n <= 0 or rs.k <= 0 or ecc_bytes_per_chunk < 0 or correction_capacity_bytes < 0:
             raise ValueError(f"RS init failed, invalid parameters...")
        print(f"Reed-Solomon 成功初始化: n={rs.n}, k={rs.k}, ecc_bytes={ecc_bytes_per_chunk}, data_bytes={data_bytes_per_chunk}, correction_capacity_bytes={correction_capacity_bytes}")
    except Exception as e: print(f"初始化 Reed-Solomon 失敗: {e}"); return
    # --- RS 初始化結束 ---

    with torch.no_grad():
        with precision_scope("cuda"):
            # --- (保持 v20 的 num_prompts_to_process 邏輯) ---
            num_prompts_to_process = opt.num_test_prompts if opt.num_test_prompts > 0 else len(prompts)
            num_prompts_to_process = min(len(prompts), num_prompts_to_process)
            print(f"Processing first {num_prompts_to_process} prompts...")

            for j in tqdm(range(num_prompts_to_process)):
                cur_prompt = prompts[j]
                print(f"\nProcessing prompt [{j+1}/{num_prompts_to_process}]: {cur_prompt}")
                try: c, uc = load_model_and_get_prompt_embedding(model, opt, [cur_prompt])
                except Exception as e: print(f"錯誤：處理 prompt '{cur_prompt}' 時，獲取 embedding 失敗: {e}"); continue

                latent_shape = (batch_size, opt.C, int(height // opt.f), int(width // opt.f))

                # <--- (保持 v20 的 ECC 編碼邏輯 1.a 到 1.h) ---
                # 1. 訊息編碼 (ECC Encoding using RS)
                total_elements = np.prod(latent_shape); total_bits_capacity = total_elements * bits
                total_bytes_capacity = total_bits_capacity // 8
                codeword_bytes_per_chunk = rs.n
                num_chunks = math.floor(total_bytes_capacity / codeword_bytes_per_chunk)
                if num_chunks == 0: print(f"錯誤：總容量不足以容納一個 RS chunk"); continue
                total_data_bytes = num_chunks * data_bytes_per_chunk
                total_codeword_bytes = num_chunks * codeword_bytes_per_chunk
                total_codeword_bits = total_codeword_bytes * 8
                # 1.a Ground Truth bytes
                gt_message_bytes_full = bytearray(os.urandom(total_data_bytes))
                # 1.b ECC 編碼 (分塊)
                encoded_message_bytes_list = []; encode_success = True
                for i in range(num_chunks):
                    start = i * data_bytes_per_chunk; end = start + data_bytes_per_chunk
                    chunk_data = gt_message_bytes_full[start:end]
                    if len(chunk_data) != data_bytes_per_chunk: print(f"錯誤: 第 {i} 個數據塊長度不正確"); encode_success = False; break
                    try:
                        chunk_data_gf = GF(np.frombuffer(chunk_data, dtype=np.uint8))
                        encoded_chunk_gf = rs.encode(chunk_data_gf)
                        encoded_chunk_bytes = bytearray(encoded_chunk_gf.tobytes())
                        if len(encoded_chunk_bytes) != codeword_bytes_per_chunk: print(f"錯誤: 第 {i} 塊 RS encode 後長度不正確"); encode_success = False; break
                        encoded_message_bytes_list.append(encoded_chunk_bytes)
                    except Exception as e_enc: print(f"錯誤: 第 {i} 塊 RS encode 失敗: {e_enc}"); encode_success = False; break
                if not encode_success: acc_records.append(0.0); raw_acc_records.append(0.0); continue
                encoded_message_bytes = b''.join(encoded_message_bytes_list)
                # 1.c 轉 bits
                encoded_bits = np.unpackbits(np.frombuffer(encoded_message_bytes, dtype=np.uint8))
                # 1.d 填充/截斷
                final_encoded_bits = np.zeros(total_bits_capacity, dtype=np.uint8)
                copy_len = min(len(encoded_bits), total_codeword_bits, total_bits_capacity)
                final_encoded_bits[:copy_len] = encoded_bits[:copy_len]
                # 1.e 建立 random_input
                if bits > 1:
                    remainder = len(final_encoded_bits) % bits
                    if remainder != 0: final_encoded_bits = final_encoded_bits[:-remainder]
                    if len(final_encoded_bits) == 0: print("錯誤: 處理多位元時..."); continue
                    final_encoded_bits_padded = final_encoded_bits.reshape(-1, bits)
                    pack_fn = np.frompyfunc(lambda x: int("".join(map(str, x)), 2), 1, 1)
                    random_input_int = pack_fn(final_encoded_bits_padded)
                    num_elements_fit = len(random_input_int); target_elements = np.prod(latent_shape)
                    if num_elements_fit < target_elements:
                        padding_elements = np.zeros(target_elements - num_elements_fit, dtype=random_input_int.dtype)
                        random_input_int = np.concatenate([random_input_int, padding_elements])
                    elif num_elements_fit > target_elements: random_input_int = random_input_int[:target_elements]
                    random_input = random_input_int.reshape(latent_shape)
                else: random_input = final_encoded_bits.reshape(latent_shape)
                # 1.f ori_sample
                random_input_ori_sample = None
                if mapping_func.need_uniform_sampler: random_input_ori_sample = np.random.rand(*latent_shape)
                if mapping_func.need_gaussian_sampler: random_input_ori_sample = np.random.randn(*latent_shape)
                # 1.g mapping args
                if mapping_type == 'ours_mapping':
                    seed_shuffle = np.random.randint(0, 2 ** 32, 1); seed_kernel = np.random.randint(0, 2 ** 32, 1)
                    random_input_args = dict(seed_kernel=seed_kernel, seed_shuffle=seed_shuffle)
                else: random_input_args = dict()
                # 1.h 嵌入
                init_latent = mapping_func.encode_secret(secret_message=random_input, ori_sample=random_input_ori_sample, **random_input_args).astype(np.float32)
                init_latent = torch.from_numpy(init_latent).to(device)
                # <--- ECC 編碼部分結束 ---


                # --- (省略 Diffusion 生成/攻擊/反向過程，保持 v20 不變) ---
                shape = init_latent.shape[1:]
                z_0, _ = sampler.sample(steps=opt.dpm_gen_steps, unconditional_conditioning=uc, conditioning=c, batch_size=opt.n_samples, shape=shape, verbose=False, unconditional_guidance_scale=opt.scale, eta=opt.ddim_eta, order=opt.dpm_order, x_T=init_latent, width=width, height=height, DPMencode=False, DPMdecode=True)
                x0_samples = model.decode_first_stage(z_0)
                x0_samples = attack_func(x0_samples, factor=attack_factor, tmp_image_name=tmp_image_name).to(device)
                init_latent_hat = model.get_first_stage_encoding(model.encode_first_stage(x0_samples))
                z_enc, _ = sampler.sample(steps=opt.dpm_inv_steps, unconditional_conditioning=uc, conditioning=c, batch_size=opt.n_samples, shape=shape, verbose=False, unconditional_guidance_scale=opt.scale, eta=opt.ddim_eta, order=opt.dpm_order, x_T=init_latent_hat, width=width, height=height, DPMencode=True)

                distance = (init_latent.cpu() - init_latent_hat.cpu()).abs().mean()
                print(f"encoder-decode error: {distance:.6f}")
                recon_distance = (init_latent.cpu() - z_enc.cpu()).abs().mean()
                print(f"recon-error: {recon_distance:.6f}")


                # <--- MODIFICATION START: 2. 訊息解碼 (使用 errors="raise") ---
                pred_noise = z_enc.clone().cpu().numpy()
                recon_latent = mapping_func.decode_secret(pred_noise=pred_noise, **random_input_args)

                # --- (保持 v20 的 2.b 到 2.d 邏輯: recon_latent -> received_bytes_all) ---
                if bits > 1:
                    max_gray_idx = len(gray_list) - 1
                    recon_latent_clipped = np.clip(recon_latent, 0, max_gray_idx).astype(np.int32)
                    try: trans_fn = np.frompyfunc(lambda x: int(gray_list[x], 2), 1, 1); recon_gray_int = trans_fn(recon_latent_clipped)
                    except IndexError: print("錯誤: Gray list 索引超出範圍。"); acc=0.0; raw_acc_records.append(0.0); acc_records.append(acc); continue
                    format_fn = np.frompyfunc(lambda x: format(x, f'0{bits}b'), 1, 1); bit_strings = format_fn(recon_gray_int)
                    joined_bit_strings = "".join(bit_strings.flatten())
                    if not all(c in '01' for c in joined_bit_strings): print("錯誤: Gray code 解碼後包含無效字元。"); acc=0.0; raw_acc_records.append(0.0); acc_records.append(acc); continue
                    try: received_bits_flat = np.array(list(joined_bit_strings), dtype=np.uint8)
                    except ValueError: print("錯誤: 無法將解碼後的字串轉換為位元陣列。"); acc=0.0; raw_acc_records.append(0.0); acc_records.append(acc); continue
                else:
                    recon_latent_binary = np.clip(np.round(recon_latent), 0, 1).astype(np.uint8)
                    received_bits_flat = recon_latent_binary.flatten()
                # 2.c & 2.d: 截取 ECC 相關位元並轉換為 bytearray
                total_bits_for_decode = total_codeword_bits
                total_bytes_for_decode = total_codeword_bytes
                if len(received_bits_flat) < total_bits_for_decode:
                     print(f"錯誤: 接收到的總位元數不足 RS 解碼。")
                     acc=0.0; raw_acc_records.append(0.0); acc_records.append(acc); continue
                received_bits_for_decode_all = received_bits_flat[:total_bits_for_decode]
                remainder_bits = len(received_bits_for_decode_all) % 8
                if remainder_bits != 0:
                    padding_bits = np.zeros(8 - remainder_bits, dtype=np.uint8)
                    received_bits_for_decode_all = np.concatenate([received_bits_for_decode_all, padding_bits])
                try: received_bytes_all = bytearray(np.packbits(received_bits_for_decode_all))
                except ValueError: print(f"錯誤: np.packbits 無法處理 received_bits"); acc=0.0; raw_acc_records.append(0.0); acc_records.append(acc); continue
                if len(received_bytes_all) < total_bytes_for_decode:
                    padding_byte_arr = bytearray(total_bytes_for_decode - len(received_bytes_all))
                    received_bytes_all += padding_byte_arr
                elif len(received_bytes_all) > total_bytes_for_decode:
                     received_bytes_all = received_bytes_all[:total_bytes_for_decode]

                # <--- ACTUAL FIX: 計算 Raw Accuracy ---
                prompt_raw_bit_errors = 0; prompt_total_msg_bits = 0; raw_byte_acc_list = []
                for i in range(num_chunks):
                    chunk_start_byte = i * codeword_bytes_per_chunk
                    chunk_end_byte = chunk_start_byte + codeword_bytes_per_chunk
                    received_chunk_bytes = received_bytes_all[chunk_start_byte:chunk_end_byte]
                    gt_chunk_start_byte = i * data_bytes_per_chunk
                    gt_chunk_end_byte = gt_chunk_start_byte + data_bytes_per_chunk
                    gt_chunk_data = gt_message_bytes_full[gt_chunk_start_byte:gt_chunk_end_byte]
                    received_data_chunk_bytes = received_chunk_bytes[:data_bytes_per_chunk]
                    if len(received_data_chunk_bytes) == len(gt_chunk_data):
                        gt_chunk_bits = np.unpackbits(np.frombuffer(gt_chunk_data, dtype=np.uint8))
                        received_chunk_bits = np.unpackbits(np.frombuffer(received_data_chunk_bytes, dtype=np.uint8))
                        chunk_msg_len_bits = min(len(gt_chunk_bits), len(received_chunk_bits))
                        errors_in_chunk = np.sum(gt_chunk_bits[:chunk_msg_len_bits] != received_chunk_bits[:chunk_msg_len_bits])
                        prompt_raw_bit_errors += errors_in_chunk
                        prompt_total_msg_bits += chunk_msg_len_bits
                        # 同時計算字節準確率
                        byte_errors_in_chunk = sum(b1 != b2 for b1, b2 in zip(gt_chunk_data, received_data_chunk_bytes))
                        raw_byte_acc_list.append(1.0 - byte_errors_in_chunk / data_bytes_per_chunk if data_bytes_per_chunk > 0 else 1.0)
                    else:
                        prompt_raw_bit_errors += data_bytes_per_chunk * 8
                        prompt_total_msg_bits += data_bytes_per_chunk * 8
                        raw_byte_acc_list.append(0.0)
                raw_acc_prompt = 1.0 if prompt_total_msg_bits == 0 else max(0.0, 1.0 - prompt_raw_bit_errors / prompt_total_msg_bits)
                avg_raw_byte_acc = sum(raw_byte_acc_list) / len(raw_byte_acc_list) if raw_byte_acc_list else 1.0
                raw_acc_records.append(raw_acc_prompt)
                print(f"原始準確率 (Raw Bit Acc before RS): {raw_acc_prompt:.6f} ({prompt_raw_bit_errors}/{prompt_total_msg_bits} bit errors)")
                print(f"平均原始字節準確率 (Avg Raw Byte Acc before RS): {avg_raw_byte_acc:.6f}")
                # <--- END OF ACTUAL FIX ---

                # 2.e 執行 ECC 解碼與糾錯 (分塊處理 for RS, 使用 errors="raise")
                decoded_message_bytes_list = []; total_corrected_symbols = 0; decode_success = True
                try: # <--- ACTUAL FIX: 將 try 移到迴圈外 ---
                    for i in range(num_chunks):
                        chunk_start = i * codeword_bytes_per_chunk
                        chunk_end = chunk_start + codeword_bytes_per_chunk
                        received_chunk_bytes = received_bytes_all[chunk_start:chunk_end]

                        if len(received_chunk_bytes) != codeword_bytes_per_chunk:
                            print(f"錯誤: 第 {i} 塊 RS 接收到的 bytes 長度不符。")
                            decode_success = False; break

                        received_chunk_gf = GF(np.frombuffer(received_chunk_bytes, dtype=np.uint8))

                        # <--- ACTUAL FIX: 使用 errors="raise" ---
                        # decode 返回糾正後的 message (長度 k), 如果失敗會拋出 galois.UncorrectableError
                        decoded_chunk_gf, Nerr = rs.decode(received_chunk_gf, errors="return-Nerr") # 返回解碼結果和錯誤數量
                        # <--- END OF ACTUAL FIX ---

                        # 檢查 Nerr 是否表示失敗 (通常是 -1 或 > t)
                        if Nerr < 0 or Nerr > correction_capacity_bytes:
                            print(f"RS 第 {i} 塊解碼失敗 (報告 {Nerr} 字節錯誤 > 容量 {correction_capacity_bytes})")
                            decode_success = False; break
                        else:
                            total_corrected_symbols += Nerr # 累加糾正的字節數 (符號數)
                            # 提取數據部分並轉回 bytearray
                            # decoded_chunk_gf 應該就是 message 部分
                            if len(decoded_chunk_gf) != data_bytes_per_chunk:
                                print(f"警告: 第 {i} 塊解碼後數據長度 {len(decoded_chunk_gf)} 與預期 {data_bytes_per_chunk} 不符。將截斷/填充。")
                                if len(decoded_chunk_gf) > data_bytes_per_chunk: decoded_chunk_gf = decoded_chunk_gf[:data_bytes_per_chunk]
                                else: # 應該不會發生
                                     padding_gf = GF.Zeros(data_bytes_per_chunk - len(decoded_chunk_gf))
                                     decoded_chunk_gf = galois.np.concatenate((decoded_chunk_gf, padding_gf))

                            decoded_data_bytes = bytearray(decoded_chunk_gf.tobytes())
                            # 再次確認 byte 長度
                            if len(decoded_data_bytes) != data_bytes_per_chunk:
                                print(f"警告: 第 {i} 塊最終 byte 長度不符 {len(decoded_data_bytes)}/{data_bytes_per_chunk}")
                                if len(decoded_data_bytes) > data_bytes_per_chunk: decoded_data_bytes = decoded_data_bytes[:data_bytes_per_chunk]
                                else: decoded_data_bytes += bytearray(data_bytes_per_chunk - len(decoded_data_bytes))

                            decoded_message_bytes_list.append(decoded_data_bytes)

                # <--- ACTUAL FIX: 捕捉 galois.UncorrectableError ---
                except galois.UncorrectableError as e:
                    print(f"RS 第 {i} 塊解碼失敗 (錯誤過多，無法糾正): {e}")
                    decode_success = False
                # <--- END OF ACTUAL FIX ---
                except Exception as e:
                    print(f"RS 第 {i} 塊解碼過程中發生未知異常: {e}")
                    traceback.print_exc()
                    decode_success = False

                # 2.f & 2.g 計算最終準確率 (使用 byte 比較)
                if decode_success:
                    decoded_message_bytes_full = b''.join(decoded_message_bytes_list)
                    # --- (保持 v20 的 byte 比較邏輯) ---
                    if len(decoded_message_bytes_full) != len(gt_message_bytes_full):
                         print(f"警告: 最終解碼後 byte 長度不符。")
                         num_mismatched_bytes = -1; acc = 0.0
                    else:
                        num_mismatched_bytes = sum(b1 != b2 for b1, b2 in zip(decoded_message_bytes_full, gt_message_bytes_full))
                        acc = 1.0 if num_mismatched_bytes == 0 else 0.0
                    print(f'RS 總共成功糾正 {total_corrected_symbols} 字節, 不匹配字節數: {num_mismatched_bytes}, 最終準確率: {acc:.6f}')
                else:
                    acc = 0.0 # 解碼失敗
                    print(f'RS 解碼失敗，最終準確率: {acc:.6f}')

                acc_records.append(acc) # 記錄 1.0 或 0.0
                # <--- ECC 解碼部分結束 ---

                if not decode_success: continue # 跳到下一個 prompt

            # 迴圈結束後計算最終平均準確率和成功率
            if not acc_records: print("\n沒有成功處理任何 prompt。")
            else:
                final_avg_acc = sum(acc_records) / len(acc_records)
                success_rate = sum(1 for x in acc_records if x == 1.0) / len(acc_records)
                final_avg_raw_acc = sum(raw_acc_records) / len(raw_acc_records) if raw_acc_records else 0.0
                print(f'\nFinal average raw accuracy (before RS): {final_avg_raw_acc:.6f}')
                print(f'Final average accuracy (after RS): {final_avg_acc:.6f}')
                print(f'Success rate (accuracy == 1.0): {success_rate:.2%}')


if __name__ == "__main__":
    main()