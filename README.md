# Poisson-VAE

β-VAE phát hiện xâm nhập mạng không giám sát. Các đặc trưng đếm (số gói tin, số kết nối, số lần đăng nhập thất bại, ...)
được mô hình hoá bằng phân phối Poisson hoặc nhị thức âm (Negative Binomial) thay cho MSE, và điểm bất thường được tính
bằng độ lệch deviance thay cho log độ hợp lý âm (Negative Log-Likelihood).
Kiến trúc cơ sở: Baptiste et al., arXiv:2602.19785.

## Kết quả

AUROC (%) của điểm tái tạo, chuẩn hoá z-score, trung bình trên 7 giá trị β × 4 seed (`results/grid`):

| Bộ dữ liệu | Cột đếm / cột số | MSE | Poisson + deviance | NegBin + deviance | p (NegBin so với MSE) |
|---|---|---|---|---|---|
| NSL-KDD | 16/34 | 97,25 | 97,78 | **98,13** | < 0,001 |
| UNSW-NB15 | 14/37 | 87,95 | 88,14 | **88,93** | < 0,001 |
| CIC-IDS2017 | 3/55 | 90,41 | 90,27 | **91,75** | 0,091 |
| CIC-DDoS2019 | 3/55 | **97,75** | 96,89 | 97,43 | 0,077 |

Phương pháp cao hơn MSE có ý nghĩa thống kê trên hai bộ có nhiều cột đếm; trên hai bộ còn lại chênh lệch không có ý nghĩa thống kê.
Giá trị p lấy từ kiểm định hoán vị phân tầng theo β.

## Cài đặt

Cần Python ≥ 3.10. GPU không bắt buộc nhưng nên có; mã tự dùng CUDA nếu tìm thấy.

```bash
git clone https://github.com/vnminh/Poisson-VAE.git && cd Poisson-VAE
pip install -r requirements.txt
```

`pyod` và `deepod` chỉ cần cho các phương pháp so sánh `ecod`, `copod`, `dif`, `neutral`, `icl`.

## Dữ liệu

Liên kết tải của cả bốn bộ nằm trong [`datalink.txt`](datalink.txt). Tải tự động vào `data/` (thư mục này không được đưa lên git):

```bash
bash scripts/download_data.sh                     # cả bốn bộ, khoảng 3,5 GB
bash scripts/download_data.sh nslkdd unswnb15     # chỉ tải một số bộ
```

```
data/
  nsl-kdd/KDDTrain+.txt, KDDTest+.txt
  cic-ids2017.zip
  unsw-nb15.zip
  cic-ddos2019/CSV-01-12.zip, CSV-03-11.zip
```

Không cần giải nén bằng tay. Hai bộ CIC được tiền xử lý ở lần chạy đầu rồi lưu vào `cache_z.npz` (CIC-IDS2017 cần khoảng
9 GB RAM và 2,2 GB đĩa cho mỗi file cache).

Tập huấn luyện chỉ gồm lưu lượng bình thường; tập đánh giá gồm lưu lượng bình thường còn lại và lưu lượng tấn công:

| `--dataset` | Huấn luyện | Đánh giá: bình thường | Đánh giá: tấn công |
|---|---|---|---|
| `nslkdd` | 67.343 (KDDTrain+) | 9.711 (KDDTest+) | 71.463 |
| `cicids2017` | 529.918 (thứ Hai) | 1.743.179 (thứ Ba – thứ Sáu) | 557.646 |
| `unswnb15` | 56.000 (tập huấn luyện) | 37.000 (tập kiểm tra) | 164.673 |
| `cicddos2019` | 56.863 (ngày thứ nhất) | 56.965 (ngày thứ hai) | 852.312 (tối đa 50.000 luồng mỗi kiểu mỗi ngày) |

Mặc định, mọi cột số được chuẩn hoá z-score bằng trung bình và độ lệch chuẩn của tập huấn luyện; cột đếm giữ thêm giá trị thô để làm
đích tái tạo cho Poisson và nhị thức âm.

## Chạy thực nghiệm

Mọi thực nghiệm chạy qua `run.py`, chỉ thay tham số:

```bash
python run.py --dataset nslkdd --method negbin --beta 1e-5 --seeds 4        # một cấu hình
python run.py --dataset nslkdd unswnb15 --method mse log1p negbin iforest   # nhiều cấu hình
python run.py --preset controls                                             # cả một thực nghiệm
python run.py --report runs/controls                                        # bảng kết quả và kiểm định thống kê
```

| `--preset` | Nội dung |
|---|---|
| `grid` | 4 bộ dữ liệu × {mse, poisson, negbin} × 7 β × 4 seed |
| `controls` | NSL-KDD và UNSW-NB15, 10 seed: 8 phương pháp β-VAE ở β = 1e-5; mse, log1p, negbin, log1p_in, negbin_in ở β = 0,1 |
| `baselines` | các phương pháp không giám sát khác (10 seed; dif, neutral, icl 3 seed; hai bộ CIC 4 phương pháp, 4 seed) |

| Tham số | Ý nghĩa |
|---|---|
| `--dataset` | `nslkdd`, `cicids2017`, `unswnb15`, `cicddos2019` |
| `--method` | xem bảng dưới; đi cùng `--preset` thì chỉ chạy các phương pháp được nêu |
| `--beta` | trọng số KL của β-VAE (mặc định 1e-5) |
| `--seeds` | số seed, chạy từ 0 đến n − 1 (mặc định 4) |
| `--epochs` | mặc định 200 (neutral 20, icl 5); số khác được ghi thêm vào tên file (`_e<số>`) |
| `--device` | `auto` (dùng CUDA nếu có), `cpu`, `cuda` |
| `--log1p-input` | dùng log(1 + x) của cột đếm làm đầu vào cho các phương pháp so sánh |
| `--out` | thư mục kết quả (mặc định `runs/<preset>` hoặc `runs/custom`) |
| `--rescore` | tính lại kết quả β-VAE từ trọng số đã lưu, không huấn luyện lại |
| `--dry-run` | chỉ liệt kê các cấu hình sẽ chạy |

Cấu hình nào đã có đủ kết quả thì được bỏ qua, nên có thể dừng rồi chạy tiếp.

### Phương pháp

| `--method` | Cách tính sai số của cột đếm trong β-VAE |
|---|---|
| `mse` | MSE trên z-score (đối chứng gốc) |
| `log1p` | MSE trên z-score của log(1 + x) |
| `huber` | 2 × Huber (δ = 1) trên z-score |
| `gauss` | Gauss, mỗi cột một phương sai được học |
| `poisson` | huấn luyện bằng NLL Poisson, chấm điểm bằng deviance |
| `negbin` | huấn luyện bằng NLL nhị thức âm, chấm điểm bằng deviance (đề xuất) |
| `log1p_in`, `negbin_in` | như `log1p`, `negbin`, đầu vào bộ mã hoá cũng dùng log(1 + x) |

Phương pháp so sánh: `iforest`, `ocsvm`, `ae`, `dsvdd`, `dagmm`, `ecod`, `copod`, `dif`, `neutral`, `icl`.

### Kết quả lưu ra

Mỗi cấu hình ghi một file `<out>/<dataset>/<method>_b<beta>.json`, theo từng seed. Mỗi cách chấm điểm có AUROC, AUPRC, TPR tại
FPR 1% và 5%:

- `raw`: tổng sai số tái tạo (điểm chính)
- `nll`: như `raw` nhưng cột đếm chấm bằng NLL thay cho deviance (chỉ Poisson và nhị thức âm)
- `znorm`, `ecdf`: chuẩn hoá từng nhóm cột theo tập huấn luyện rồi cộng lại
- `no_count`, `count_only`: bỏ nhóm cột đếm, hoặc chỉ dùng nhóm cột đếm

### Trọng số mô hình

Mỗi cấu hình β-VAE lưu thêm trọng số ở `<out>/<dataset>/<method>_b<beta>.pt`: một file chứa mô hình của mọi seed (chiều đầu của
mỗi tensor là seed) kèm cấu hình huấn luyện. Các phương pháp so sánh không lưu mô hình. Chấm điểm lại hoặc nạp vào Python:

```bash
python run.py --dataset nslkdd --method negbin --beta 1e-5 --rescore
```

```python
from poisson_vae.data import load_dataset
from poisson_vae.vae import load_model, score
D = load_dataset("nslkdd", "data")
model, config = load_model(D, "runs/custom/nslkdd/negbin_b1e-05.pt")
S, nll = score(model, D, config["method"])     # S: [seed, dòng, nhóm cột]
```

## Kết quả lưu sẵn

`results/` chứa kết quả dùng trong bài, đọc được ngay mà không cần tải dữ liệu:

```bash
python run.py --report results/grid results/controls results/baselines
```

AUROC (%) ở β = 1e-5, 10 seed (`results/controls`):

| Bộ dữ liệu | MSE | Huber | Gauss | log1p | Poisson | NegBin |
|---|---|---|---|---|---|---|
| NSL-KDD | 97,36 ± 0,25 | 97,55 ± 0,40 | 96,84 ± 0,70 | 97,90 ± 0,35 | 97,96 ± 0,22 | **98,08 ± 0,19** |
| UNSW-NB15 | 88,13 ± 0,52 | 87,18 ± 0,49 | 86,33 ± 0,86 | **89,71 ± 0,69** | 88,22 ± 0,52 | 88,75 ± 0,47 |

Trên NSL-KDD, NegBin và log1p tương đương trong biên ± 0,5 điểm; trên UNSW-NB15, log1p cao hơn NegBin.

Lưu ý khi so với số chạy lại:

- `results/grid` được tạo bằng phiên bản mã trước, huấn luyện từng mô hình riêng; `run.py` huấn luyện các seed cùng lúc
  với chuỗi nhiễu lấy mẫu khác, nên giá trị từng seed không trùng.
- Sai số làm tròn khác nhau giữa các máy, giữa CPU và GPU, nên AUROC từng seed của mạng nơ-ron có thể lệch khoảng 1 điểm.
- `icl` mới có kết quả trên NSL-KDD.

## Kiểm tra mã

```bash
python tests/test_core.py     # không cần dữ liệu
```

## Cấu trúc

```
run.py                     điểm chạy duy nhất
datalink.txt               liên kết tải dữ liệu
poisson_vae/
  data/                    đọc và tiền xử lý bốn bộ dữ liệu
  losses.py                NLL và deviance của Poisson / nhị thức âm
  vae.py                   β-VAE, các hàm mất mát cột đếm, huấn luyện
  scoring.py               các cách chấm điểm và độ đo
  baselines.py             các phương pháp so sánh
  report.py                bảng kết quả, kiểm định Wilcoxon + Holm, TOST, hoán vị
scripts/download_data.sh   tải dữ liệu
results/                   kết quả dùng trong bài (grid, controls, baselines)
tests/test_core.py         kiểm tra nhanh
```
