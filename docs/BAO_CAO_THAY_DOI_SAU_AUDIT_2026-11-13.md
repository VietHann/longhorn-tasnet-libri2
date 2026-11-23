# Báo cáo thay đổi sau audit Longhorn-TasNet

> **Ngày:** 13/11/2026  
> **Repository:** [VietHann/longhorn-tasnet-libri](https://github.com/VietHann/longhorn-tasnet-libri)  
> **Phạm vi:** So sánh mã gốc tại `2ff76f7` với bản sửa tại `11897d7`, được merge qua [PR #1](https://github.com/VietHann/longhorn-tasnet-libri/pull/1).  
> **Merge commit trên main:** `4c4e9148a87b56cff5253284aec43bec345cecca`.  
> **Tổng quan:** 18 commit sửa đổi; 61 file thay đổi (trong đó xóa 19 file bytecode được track).  
> **Kiểm thử đã xác nhận:** GitHub Actions [run #43347070777](https://github.com/VietHann/longhorn-tasnet-libri/actions/runs/43347070777) gồm hai job thành công; **19/19 test CPU đạt**.  
> **Giới hạn:** Chưa chứng minh chất lượng/tốc độ tối ưu trên GPU thật, chưa chạy full train NCCL nhiều GPU hoặc kiểm thử CUDA extension đã biên dịch trên môi trường đích.

## 1. Mục tiêu và nguyên tắc

Mục tiêu của đợt audit là **sửa lỗi đúng đắn của dữ liệu, loss, đánh giá, DDP và khôi phục trạng thái train trước**, sau đó giảm chi phí bộ nhớ và bổ sung công cụ đo lường. Không mặc định rằng code chạy qua unit test là đã cải thiện SI-SNRi hoặc throughput. Mọi kết quả liên quan GPU, kernel và audio thật vẫn phải được đo trên cùng cấu hình, checkpoint và tập test.

Đây là **báo cáo thay đổi hành vi**, không phải tuyên bố đã giải quyết tất cả rủi ro nghiên cứu/phát triển.

## 2. Bảng so sánh trước và sau sửa

| Nhóm | Trước audit | Sau audit | Lưu ý |
|---|---|---|---|
| **Chọn bộ dữ liệu** | Script train luôn gọi `utils.prepare_data`, khiến YAML LibriMix dễ chạy nhầm logic tạo CSV LRS2. | Chọn rõ `dataset_type: librimix` hoặc `lrs2`, gọi đúng preparer; có kiểm tra các CSV sau chuẩn bị. | Cần đặt `data_folder`, `train_data`, `sample_rate` đúng môi trường. |
| **Manifest LibriMix** | Logic tạo manifest LibriMix chưa được dùng đúng trong entrypoint train. | Hỗ trợ train-100/train-360, dev/test, `wav8k`/`wav16k`, 2/3 nguồn và chọn `mix_clean`/`mix_both`. | Dạng 3 nguồn yêu cầu `s3` và CSV tương ứng. |
| **Metadata WAV** | `duration` CSV cố định `1.0`; sample rate và số kênh có thể sai mà không bị phát hiện sớm. | Lấy duration thật từ file WAV; kiểm tra mono, sample rate, file tồn tại; thêm preflight kiểm tra các nguồn có cùng số frame. | Việc kiểm tra toàn bộ dữ liệu tăng I/O; có chế độ lấy mẫu. |
| **PIT SI-SNR loss** | Tính loss trên tensor batch gồm cả đuôi padding, gây sai lệch với câu ngắn. | `pit_loss_with_lengths` đánh giá phần tín hiệu hợp lệ theo từng utterance, giữ hàm PIT hiện có. | Batch có độ dài không đều có thể chậm hơn vì tính từng mẫu. |
| **Cắt tín hiệu train** | Random crop theo kích thước tensor có thể lấy vùng padding của utterance ngắn. | Crop mixture/source cùng vị trí, giới hạn offset theo tín hiệu hợp lệ và cập nhật `mix_lens`. | Chưa xử lý toàn bộ hiệu ứng ngữ cảnh hai chiều của padding trong model khi train batch. |
| **Đánh giá validation** | Có thể bỏ batch cuối do `drop_last=True` và dùng batch padded. | `drop_last=False`, validation `batch_size=1` để tránh ảnh hưởng padding lên mô hình bidirectional. | Đánh giá có thể chậm hơn nhưng nhất quán hơn. |
| **SI-SNR/SI-SNRi CSV** | `save_results` ghi trực tiếp negative PIT loss, khiến cột SI-SNR/SI-SNRi bị đảo dấu. | Đổi về giá trị dB dương theo quy ước đánh giá; hàm evaluate checkpoint cùng quy ước. | Các CSV cũ cần đánh giá lại, **không so sánh trực tiếp**. |
| **Softmax mask** | Chuẩn hóa theo channel (`dim=2`) trong nhánh softmax. | Chuẩn hóa theo speaker (`dim=0`). | Nhánh ReLU mặc định không chịu ảnh hưởng của lỗi này. |
| **Reset trọng số** | Duyệt `.modules()` rồi đệ quy làm một số layer được reset nhiều lần. | Đệ quy qua `.children()` để duyệt đúng một lần mỗi layer. | Vẫn cần kiểm tra riêng logic custom initialization khi đổi kiến trúc. |
| **DDP skip batch** | Mỗi rank tự quyết định update/skip; có thể làm lệch trọng số khi loss không hợp lệ. | Đồng bộ valid flag trước backward, đồng bộ kiểm tra gradient, skip optimizer nhất quán giữa ranks. | Test Gloo CPU 2 tiến trình đã đạt; **chưa xác nhận NCCL/GPU thật**. |
| **Backward khi loss lỗi** | `NaN * 0` từ prediction vẫn có thể truyền gradient NaN. | Dummy backward tạo loss zero dựa trên parameter thay vì prediction lỗi. | Không thay thế việc điều tra nguồn gây NaN. |
| **LR scheduler/resume** | Warmup/cosine được tạo/ghi nhận không nhất quán; tham số `verbose` không tương thích PyTorch mới. | `utils/lr_schedule.py` thống nhất warmup+cosine theo optimizer step; scheduler được lưu dưới tên `step_scheduler_v2`. | Resume checkpoint cũ có nhánh khôi phục best-effort; không bảo đảm tái lập đúng từng bước. |
| **Longhorn reference scan** | Tiền tính các tensor gate kích thước lớn `[B,D,L,N]`, dễ tăng RAM/VRAM. | Tính recurrent theo timestep, giảm tensor trung gian lớn; thêm test parity output/gradient. | Reference vẫn là vòng lặp tuần tự và **không phải kernel nhanh**. |
| **CUDA backend** | Không có cảnh báo đủ rõ khi rơi về reference chậm. | `LONGHORN_SCAN_BACKEND=auto/cuda/reference`; chế độ `cuda` fail-fast khi thiếu extension. | Chưa biên dịch/benchmark kernel trên GPU đích. |
| **Dynamic mixing** | Speaker ID cố định 3 ký tự; noise và source có trường hợp không cùng độ dài; chuẩn hóa dễ chia 0. | Tách ID đúng kiểu LibriSpeech, kiểm tra speaker khác nhau, đồng bộ độ dài và bảo vệ phép chia. | Cần nghe và đo tập dữ liệu thật, đặc biệt trường hợp noise. |
| **Speed perturbation** | Có nguy cơ vô tình xóa thành phần noise khi tái tạo mixture bằng tổng nguồn speech. | Bảo toàn residual/noise và perturb tương ứng; không gọi speed perturb khi chỉ bật random shift. | Cần so sánh tỷ lệ noise và chất lượng train trước/sau. |
| **Xuất audio** | Chuẩn hóa đỉnh trên tín hiệu im lặng có thể gây chia 0. | Clamp mẫu số để tránh NaN/Inf. | Không đảm bảo mọi mô hình sẽ xuất âm thanh hữu ích trên input bất thường. |
| **Inference audio dài** | Không có công cụ CLI chia chunk rõ ràng; forward toàn file có thể OOM. | `separate_audio.py` hỗ trợ full-file và chunked overlap-add, căn chỉnh hoán vị speaker giữa các chunk. | Model hai chiều không causal; kết quả chunked **khác** full-context và có thể giảm chất lượng. |
| **Hiệu năng** | Thiếu cách đo latency/VRAM chuẩn hóa. | Có CLI benchmark RTF, latency, peak GPU memory, OOM theo độ dài audio. | Chưa có số đo thực tế để kết luận nhanh hơn bao nhiêu %. |
| **Phụ thuộc/tái lập** | `requirement.txt` thiếu nhiều thư viện; README và lệnh cũ không thống nhất; có `.pyc` trong Git. | Cập nhật `requirements.txt`/README/run.txt, seed theo rank/worker; bỏ các file bytecode tracked. | Phiên bản CUDA/PyTorch và extension phải tương thích khi triển khai. |

## 3. Chi tiết kỹ thuật theo nhóm

### 3.1. Dữ liệu và manifest

**Vấn đề cũ:** Train dùng một hàm chuẩn bị dữ liệu LRS2 cả khi YAML chỉ rõ đường dẫn LibriMix. Điều này làm đường dẫn split và tên CSV không khớp, thậm chí dừng trước khi train.

**Giải pháp:** Entry point chọn preparer theo `dataset_type`; LibriMix đọc `wav8k/min/{train-100,dev,test}/{mix_clean,s1,s2}` hoặc tương ứng 16 kHz và biến thể noise. Với LRS2, giữ cấu trúc `wav16k/min/{tr,cv,tt}/{mix,s1,s2}`. CSV có `duration` thật và preflight để kiểm tra consistency.

**Các file chính:** `train_wsj0mix.py`, `utils/prepare_data_libri.py`, `utils/prepare_data.py`, `utils/validate_manifest.py`, `hparams/WSJ0Mix/*.yaml`.

### 3.2. Loss, metrics và padding

**Vấn đề cũ:** Batch được pad để có cùng chiều dài nhưng loss không phân biệt vùng âm thanh hợp lệ và vùng pad. Đồng thời `save_results` dùng loss âm như SI-SNR dương.

**Giải pháp:** `utils/length_aware_loss.py` áp dụng PIT trên từng khoảng tín hiệu hợp lệ; `utils/audio_crop.py` crop mixture/source cùng vị trí và trả về tỷ lệ valid length mới. Validation dùng batch size 1 và giữ batch cuối. Metric xuất CSV đảo dấu loss trở lại dạng SI-SNR/SI-SNRi theo dB.

**Lưu ý:** PIT loss đúng trên vùng tín hiệu hợp lệ **không tự loại bỏ** tác động của padding lên biểu diễn trong model bidirectional khi train. Đây là lý do cần kiểm tra thêm theo các batch có độ dài rất khác nhau.

### 3.3. DDP, backward và scheduler

**Vấn đề cũ:** Một GPU có thể gặp NaN và không step, GPU khác vẫn step. Nếu sau đó đồng bộ gradient, trọng số có thể không còn giống nhau. Việc nhân prediction lỗi với zero cũng không luôn an toàn cho autograd.

**Giải pháp:** All-reduce điều kiện hợp lệ để đồng bộ quyết định trên các rank; tạo zero-gradient dummy loss từ parameter, kiểm tra global gradient validity trước optimizer step; chỉ tăng step scheduler khi optimizer thực sự cập nhật. Scheduler warmup+cosine có state riêng trong checkpoint.

**Giới hạn kiểm thử:** Đã có test **Gloo CPU hai tiến trình** và test scheduler resume; **chưa chạy NCCL 2–3 GPU** cũng như kiểm tra resume full optimizer/scaler/checkpointer với dữ liệu thật.

### 3.4. Longhorn selective scan và VRAM

**Vấn đề cũ:** Reference tạo gate kích thước `[B,D,L,N]`. Với `L` lớn, nhiều layer/bidirectional, tensor trung gian có thể rất tốn bộ nhớ.

**Giải pháp:** Tính gate trong vòng lặp theo `t`, giữ state dạng `[B,D,N]`; thêm test so sánh giá trị và gradient với công thức cũ. Scan backend có thể ép dùng CUDA để báo lỗi ngay nếu chưa cài extension.

**Đánh đổi:** Giảm tensor gate trung gian không có nghĩa tự động giảm toàn bộ VRAM khi backward; autograd vẫn lưu các trạng thái cần thiết. Reference scan còn có độ trễ tuần tự lớn. Cần kernel từ [Longhorn CUDA upstream](https://github.com/Cranial-XIX/longhorn_cuda/tree/1be52220873ccc44fe84f052c150db578fcb5c33) và chạy `python -m scripts.verify_cuda_scan` để xác minh parity với bản build thật.

### 3.5. Inference audio dài

**Vấn đề cũ:** Tách audio dài bằng một lần forward có thể tốn quá nhiều VRAM; ghép các chunk một cách ngây thơ có thể đảo speaker giữa các đoạn.

**Giải pháp:** `utils/chunked_inference.py` áp dụng overlapping windows, tìm thứ tự speaker tối ưu theo vùng overlap và crossfade; `separate_audio.py` cung cấp CLI với lựa chọn resample/downmix tường minh.

**Giới hạn:** Đây là **offline chunked inference**, không phải streaming causal. Chất lượng phụ thuộc chunk size, overlap và độ ổn định speaker alignment. Phải so sánh SI-SNRi/SDRi và nghe file mẫu so với full-file trước khi dùng làm benchmark.

### 3.6. Khả năng tái lập và công cụ

- `utils/reproducibility.py`: seed cho Python/NumPy/torch theo rank và DataLoader worker.
- `scripts/benchmark_inference.py`: đo latency trung vị, real-time factor, peak GPU MiB và OOM theo duration/batch size.
- `scripts/verify_cuda_scan.py`: kiểm tra forward/backward của CUDA extension so với reference.
- `.github/workflows/smoke.yml`: compile Python, test manifest, cài CPU Torch/SpeechBrain, chạy unit test và smoke test DDP.
- `README.md`, `run.txt`, `requirements.txt`: thống nhất hướng dẫn thực thi; thêm `.gitignore` và bỏ bytecode khỏi version control.

## 4. Minh chứng kiểm thử

**GitHub Actions:** [Python smoke tests — run 43347070777](https://github.com/VietHann/longhorn-tasnet-libri/actions/runs/43347070777)

| Job | Kết quả | Những gì được kiểm tra |
|---|---|---|
| `validate` | **Success** | Compile source Python; tạo CSV LibriMix và kiểm tra metadata manifest. |
| `cpu-model-tests` | **Success** | 19 test CPU: crop, chunking, LibriMix, DDP hai tiến trình, PIT/gradient, scheduler, manifest, masknet, model forward/backward, seed, scan reference parity. |

Môi trường job CPU được chạy với Python 3.11, PyTorch 2.4.1 (CPU) và SpeechBrain 1.0.0. **Không có bằng chứng từ CI này về CUDA/NCCL/GPU throughput hay chất lượng benchmark audio thật.**

Các test và chương trình kiểm tra:

- `tests/test_length_aware_loss.py`, `tests/test_audio_crop.py`: bỏ padding và giữ tín hiệu hợp lệ.
- `tests/test_ddp_skip_protocol.py`: thử tình huống một rank có batch không hợp lệ.
- `tests/test_lr_schedule.py`: warmup/cosine và hồi phục state.
- `tests/test_scan_reference_equivalence.py`, `tests/test_model_smoke.py`: parity toán học/reference và forward-backward mô hình nhỏ.
- `tests/test_chunked_inference.py`: kiểm tra số mẫu, overlap và đảo speaker.
- `tests/test_data_preparation.py`, `tests/test_manifest.py`: kiểm tra WAV/CSV.
- `tests/test_masknet.py`, `tests/test_reproducibility.py`: softmax và randomness.

## 5. Hướng dẫn chạy lại kiểm thử và đánh giá

### 5.1. Smoke test CPU

```bash
python -m compileall -q train_wsj0mix.py evaluate_checkpoint.py modules utils tests
python -m unittest discover -s tests -v
```

### 5.2. Kiểm tra manifest thật

```bash
python -m utils.validate_manifest \
  --csv /path/to/libri2mix_train-100.csv \
  --sample_rate 8000 --num_speakers 2 --max_checks 0
```

`--max_checks 0` kiểm tra tất cả hàng; đổi thành `100` để kiểm tra lấy mẫu.

### 5.3. Kiểm tra kernel và hiệu năng GPU

Biên dịch extension Longhorn CUDA phù hợp với môi trường (xem README), sau đó:

```bash
python -m scripts.verify_cuda_scan

LONGHORN_SCAN_BACKEND=cuda python -m scripts.benchmark_inference \
  --hparams hparams/WSJ0Mix/mambatasnet_M-V3.yaml \
  --ckpt_path '/path/to/CKPT+...' \
  --seconds 3 10 --batch_size 1 --warmup 1 --repeats 5
```

Giữ nguyên GPU, CUDA/PyTorch, checkpoint, precision, sample rate và chunk policy giữa các phép so sánh; nếu không sẽ không thể quy kết thay đổi tốc độ cho bản sửa.

### 5.4. Inference audio dài

```bash
LONGHORN_SCAN_BACKEND=cuda python separate_audio.py \
  --hparams hparams/WSJ0Mix/mambatasnet_M-V3.yaml \
  --ckpt_path '/path/to/CKPT+...' \
  --input input.wav --output_dir output \
  --chunk_seconds 10 --overlap_seconds 2
```

### 5.5. Kiểm thử train multi-GPU cần thực hiện

1. Kiểm tra extension CUDA đã import được và parity forward/backward đạt.
2. Train một GPU ngắn để xác minh dataloader, loss, gradient, optimizer step.
3. Train hai rồi ba GPU với NCCL; thử batch bình thường, batch NaN/Inf và kiểm tra các rank không lệch trọng số.
4. Lưu checkpoint, dừng train, resume và so sánh LR, optimizer step, trạng thái scheduler.
5. Đánh giá **cùng checkpoint** trên dev/test và so sánh các chỉ số xuất ra; với metric CSV cũ bị đảo dấu, chạy lại evaluator.
6. Benchmark VRAM, throughput, RTF, chất lượng tách tiếng và trường hợp audio dài trước khi kết luận bản mới tối ưu hơn.

## 6. Các rủi ro/chưa xác minh sau merge

| Mức ưu tiên | Việc còn cần kiểm chứng | Tiêu chí chấp nhận |
|---|---|---|
| **P0** | CUDA scan extension theo đúng Torch/CUDA/NVIDIA GPU trên máy train | Import + parity forward/backward + train không lỗi. |
| **P0** | DDP/NCCL thực tế, đồng bộ skip và gradient | 2–3 rank train, checkpoint và trọng số nhất quán; không deadlock. |
| **P1** | Chất lượng PIT SI-SNRi/SDRi sau thay đổi loss và augmentation | So sánh trên cùng tập dev/test với checkpoint/seed cố định, mô tả chênh lệch. |
| **P1** | Checkpoint cũ + `step_scheduler_v2` | Xác minh resume lịch trình LR thực tế; chú ý nhánh best-effort. |
| **P1** | Batching độ dài không đều và ngữ cảnh bidirectional | Đo ảnh hưởng padding lên đầu ra và phân bố loss. |
| **P1** | Peak VRAM, throughput, reference vs CUDA | Có số liệu GPU thật, không chỉ suy luận từ code. |
| **P2** | Chunked inference so với full-context | Đo sai khác và độ ổn định speaker giữa chunk. |
| **P2** | Khác biệt version môi trường và full dataset | Chạy lại trên môi trường triển khai, có log và phiên bản chính xác. |

**Không kết luận “đã sửa 100%” hoặc “tối ưu nhất” khi các hạng mục trên chưa có kết quả thực nghiệm.**

## 7. Lịch sử 18 commit của đợt sửa

| # | Commit | Nội dung chính |
|---|---|---|
| 1 | `ff31c805` | Tách chuẩn bị LibriMix/LRS2 và xác thực CSV. |
| 2 | `de37af29` | Sửa metric, softmax, reset model và giao thức DDP. |
| 3 | `ed4056c1` | Dynamic mixing, noise, backend Longhorn scan. |
| 4 | `740c1882` | README, dependencies, CI smoke, xóa bytecode. |
| 5 | `b57c06ee` | Giữ residual noise, backward dummy an toàn. |
| 6 | `4af5a231` | PIT loss theo valid length và cropping. |
| 7 | `46c27e81` | Reference scan giảm gate trung gian; test gradient. |
| 8 | `5eb0051f` | Scheduler warmup/cosine có state, đồng bộ gradient overflow. |
| 9 | `45ddfa83` | CLI inference và chunk overlap-add. |
| 10 | `9998d2f3` | Thời lượng WAV thật, kiểm tra sample rate khi prepare. |
| 11 | `006108f9` | CLI preflight manifest và test regression. |
| 12 | `c54b9194` | Hướng dẫn CUDA upstream và parity probe. |
| 13 | `aa6f3ea7` | Smoke test DDP 2 tiến trình và CI full CPU tests. |
| 14 | `d2d92352` | Seed cho rank/worker. |
| 15 | `96da61fc` | Validation không padding, phát hiện NaN trước threshold. |
| 16 | `28656622` | Tách crop helper và test câu ngắn. |
| 17 | `4d8f82f4` | Benchmark latency/VRAM/RTF. |
| 18 | `11897d7a` | Smoke test encoder-masknet-decoder + PIT backward. |

**Lưu ý về nhánh:** PR #1 đã được merge vào `main` ngày 13/11/2026. Tài liệu này được thêm bằng một commit riêng sau lần merge, để phần thay đổi kỹ thuật và phần tổng kết dễ truy vết độc lập.

## 8. Kết luận

So với bản gốc, code hiện có cơ chế phân biệt LibriMix/LRS2 đúng hơn, kiểm tra metadata sớm hơn, loss và báo cáo SI-SNR nhất quán hơn, DDP có xử lý skip đồng bộ, scheduler có state để resume, reference scan giảm bộ nhớ trung gian, và có công cụ inference/benchmark/test. Kết quả **19/19 unit test CPU** cùng hai job CI thành công là cơ sở tốt cho việc triển khai thử nghiệm tiếp theo.

**Bước xác minh bắt buộc trước khi công bố kết quả nghiên cứu hoặc benchmark:** chạy lại trên GPU thật, dữ liệu thật, extension CUDA thật và đối chiếu SI-SNRi, SDRi, throughput, VRAM theo cùng thiết lập.
