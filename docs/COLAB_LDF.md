# Colab A100 — Longhorn-TasNet S + LDF / LRS2-2mix

Runbook cho branch mới `colab-a100-lrs2-s-ldf`. Không áp dụng hướng dẫn T4/SM75, FP16 thử nghiệm, run ID cũ hoặc backup vào source repo ở tài liệu trước.

## Run và cấu hình

- Repository/branch: `VietHann/longhorn-tasnet-libri2`, `colab-a100-lrs2-s-ldf`.
- YAML: `hparams/WSJ0Mix/lrs2-S-a100-ldf.yaml`.
- Run ID: `ldf-a100-fp32-seed1306-v1`.
- Drive output: `/content/drive/MyDrive/Longhorn-LRS2/ldf/runs/ldf-a100-fp32-seed1306-v1`.
- Shared dataset: `/content/LRS2-2mix_audio`, 16 kHz; dùng cùng manifest/fingerprint với baseline.
- Strict FP32, TF32 tắt, seed 1306, 200 epoch, batch 1, grad accumulation 2, Adam `1e-4`, warmup 13.900 optimizer steps, không giới hạn audio, `dynamic_mixing=False`, activation checkpointing tắt.
- Kiến trúc giữ nguyên: một `nn.Parameter` scalar gate dùng chung cho 16 Longhorn blocks; alpha khởi tạo 0.5. Fusion là `y = alpha * y_forward + (1 - alpha) * y_backward`.
- Backup repo riêng: private `VietHann/longhorn-tasnet-lrs2-model`, prefix `ldf-a100-fp32-seed1306-v1-`.

Không dùng checkpoint của baseline, LibriMix hoặc run/precision/config khác. Không tạo một gate cho mỗi block và không thay công thức LDF.

## Tạo runtime và setup

```bash
colab sessions
colab usage
colab new -s longhorn-a100 --gpu A100
colab drivemount -s longhorn-a100
colab ssh -s longhorn-a100
```

Nếu A100 không được cấp thì dừng; không fallback GPU. GitHub private access cần `gh auth status`; nếu chưa đăng nhập, dùng `gh auth login --hostname github.com --git-protocol https --web` device flow. Không chép token vào source, log hoặc tài liệu.

Setup chung (Python/Torch/CUDA toolkit/kernel một lần; kernel verification riêng cho từng repo):

```bash
cd /content/longhorn-tasnet-lrs2-model
bash scripts/setup_all.sh
```

Lệnh xác nhận Python, PyTorch/ABI, A100 compute capability 8.0, `nvcc` CUDA Toolkit 12.4, extension import và CUDA/reference forward/backward parity. CUDA driver được Colab quản lý; không cài hoặc thay driver. Không fallback âm thầm sang reference scan.

## Dataset và kiểm tra

```bash
bash scripts/prepare_dataset.sh
```

Archive nằm ở `/content/drive/MyDrive/LRS2-2mix_audio.tar` hoặc `MyDrive/Datasets/LRS2-2mix_audio.tar`; giải nén duy nhất vào SSD `/content/LRS2-2mix_audio`. Kiểm tra layout `wav16k/min/{tr,cv,tt}/{mix,s1,s2}`, WAV mono 16 kHz, alignment, lỗi đọc, split count và fingerprint. Không tạo bản copy dataset riêng cho LDF, không train trực tiếp từ Drive.

Trước training cần chạy CUDA/reference scan parity, unit tests, model forward/backward + optimizer step, xác nhận alpha nhận gradient và được cập nhật, checkpoint save/load/resume roundtrip, alpha history, benchmark audio LRS2 và restore/backup smoke. Benchmark FP32 trên cùng audio với baseline; không dùng FP16/BF16 cho training chính thức.

## Alpha history

Alpha thực tế phải được ghi từ scalar gate đã học, không tạo giá trị giả:

```text
alpha_history.txt
alpha_history.csv
alpha_history.png
```

CSV gồm `epoch,global_step,alpha,one_minus_alpha`. Lưu khởi tạo, cuối epoch, checkpoint/best/final và tiếp tục append đúng một lần khi resume. Full checkpoint/model weights chứa scalar gate; resume phục hồi alpha. Biểu đồ hiển thị theo epoch và global step. Central backup phải giữ các artifact này và checksum.

## Train, status, resume và backup

Sau khi tất cả preflight đạt, so sánh runtime audio benchmark để chọn parallel hoặc sequential; không khởi động hai writer cùng run ID:

```bash
bash scripts/benchmark_all.sh
bash scripts/train_ldf.sh --mode resume
bash scripts/status.sh
bash scripts/backup_all.sh
bash scripts/resume_all.sh --sequential
bash scripts/stop_all.sh
```

Run ID LDF đã có release history. Resume chỉ được dùng full checkpoint có run ID, precision, config fingerprint, architecture, source commit, dataset fingerprint, checksum và global step hợp lệ. So sánh Drive/GitHub và chọn bản hợp lệ mới nhất; không tự bắt đầu epoch 1 nếu chế độ resume mà thiếu checkpoint. Latest/best/final tách biệt. Snapshot giữa epoch có thể replay mẫu do DataLoader cursor chưa được lưu.

LDF checkpoint mỗi 5 phút và cuối epoch; GitHub backup chạy nền, retry và xác minh checksum, giữ ít nhất 10 snapshot cùng run và bảo vệ best/final. GitHub lỗi không làm dừng training; Drive giữ bản dự phòng. Actions chỉ đọc Release artifact đã upload, không truy cập Colab.

Alpha và metric chỉ được đưa vào dashboard sau khi đọc từ checkpoint/log thực tế. Nếu heartbeat quá cũ, status không được hiển thị là đang chạy.

## Bằng chứng runtime

Ghi `nvidia-smi`, Python/Torch/CUDA versions, dataset audit, scan parity, test results, benchmark, peak VRAM, loss/gradient stability, checkpoint roundtrip và GitHub Actions sau khi thực hiện. Tài liệu này là runbook; không xem các bước dự kiến là kết quả đã kiểm thử.
