# Tổng quan mã nguồn dự án GraphEmbedding

## 1. Giới thiệu

**Graph Embeddings for Social Network Analysis** nghiên cứu cách biểu diễn các nút trong mạng xã hội thành vector số để dùng cho những bài toán như phân loại nút, dự đoán liên kết và phát hiện cộng đồng. Mã nguồn chính dựa trên các thuật toán DeepWalk và Node2Vec; dự án còn có các triển khai LINE, SDNE, Struc2Vec và một mốc so sánh GraphSAGE trên BlogCatalog.

Khác với ví dụ Qlib về dữ liệu chứng khoán, HMM và học chuyển giao theo chế độ thị trường, dự án này làm việc với **đồ thị**: nút là thực thể, cạnh là quan hệ giữa các thực thể. Dự án không triển khai HMM, học chuyển giao tài chính, SHAP hay backtesting giao dịch.

## 2. Tổ chức mã nguồn

```text
GraphEmbedding-master/
├── ge/
│   ├── datasets.py             # Đọc dữ liệu đồ thị và đặc trưng nút từ dữ liệu local/cache
│   ├── walker.py               # Tạo random walk cho DeepWalk và Node2Vec
│   ├── alias.py                # Lấy mẫu nhanh từ phân phối rời rạc
│   ├── registry.py             # Cấu hình mặc định và factory cho DeepWalk/Node2Vec
│   ├── evaluate.py             # Phân loại nút, dự đoán cạnh, phân cụm cộng đồng
│   ├── classify.py             # Tiện ích phân loại
│   ├── utils.py                # Hàm tiện ích
│   └── models/
│       ├── deepwalk.py         # Mô hình DeepWalk
│       ├── node2vec.py         # Mô hình Node2Vec
│       ├── line.py             # Mô hình LINE
│       ├── sdne.py             # Mô hình SDNE
│       └── struc2vec.py        # Mô hình Struc2Vec
├── scripts/
│   ├── run_groups23.py         # Runner benchmark có thể tiếp tục sau gián đoạn
│   ├── run_groups23.ps1        # Cách khởi chạy runner trong PowerShell
│   ├── analysis.py             # Phân tích và tạo hình từ kết quả đã lưu
│   └── plot_embeddings.py     # Vẽ embedding đã lưu
├── tests/                      # Kiểm thử walker, mô hình và hàm đánh giá
├── data/                       # Dữ liệu cục bộ/cache; không tự tải trong benchmark
├── results/                    # CSV, log, embedding và hình kết quả
├── README.md                   # Hướng dẫn cài đặt và chạy
└── RESULTS.md                  # Bảng kết quả và các giới hạn thực nghiệm
```

## 3. Nạp và chuẩn hóa dữ liệu đồ thị

Loader trong `ge/datasets.py` trả về đồ thị NetworkX, danh sách node và nhãn theo node. Với các thí nghiệm cache-only, dữ liệu phải có sẵn cục bộ; loader không cần tải dữ liệu mới. Đồ thị được chuẩn hóa về vô hướng và bỏ self-loop trước khi đánh giá.

```python
from ge.datasets import load_dataset

graph, nodes, labels = load_dataset("pyg_blogcatalog", download=False)
print("nodes:", graph.number_of_nodes())
print("edges:", graph.number_of_edges())
print("labeled nodes:", len(labels))
```

Các biến thể dữ liệu được dùng trong báo cáo gồm LastFM Asia, Facebook Page-Page, PyG BlogCatalog và PyG Flickr. Hai biến thể PyG là dữ liệu đơn nhãn trong cấu hình này; chúng không phải chính xác các phiên bản BlogCatalog/Flickr nguyên thủy trong bài báo DeepWalk.

| Dataset | Số nút | Cạnh vô hướng | Số lớp |
|---|---:|---:|---:|
| `lastfm_asia` | 7.624 | 27.806 | 18 |
| `facebook` | 22.470 | 170.823 | 4 |
| `pyg_blogcatalog` | 5.196 | 171.743 | 6 |
| `pyg_flickr` | 7.575 | 239.738 | 9 |

Các con số là thống kê quan sát từ dữ liệu local sau khi chuẩn hóa cạnh và bỏ self-loop. Với Facebook, 171.002 dòng cạnh thô có 179 self-loop được loại bỏ.

## 4. Tạo bước đi ngẫu nhiên và học embedding

### 4.1 DeepWalk

DeepWalk khởi đầu từ các nút trong đồ thị, tạo các chuỗi bước đi ngẫu nhiên rồi dùng Word2Vec Skip-Gram để học vector nút. Các nút thường xuyên xuất hiện trong vùng lân cận của cùng các chuỗi sẽ có biểu diễn gần nhau.

### 4.2 Node2Vec

Node2Vec điều chỉnh xác suất bước tiếp theo bằng hai tham số `p` và `q`: `p` điều khiển khả năng quay lại nút trước, còn `q` điều khiển xu hướng đi gần hoặc đi xa khỏi vùng lân cận. Runner benchmark hiện dùng rejection sampling để lấy bước theo phân phối chuyển Node2Vec, tránh lưu alias table cho từng cạnh có hướng.

```python
from ge.registry import MODELS

model = MODELS["node2vec"](
    p=1.0,
    q=1.0,
    walk_length=40,
    num_walks=20,
    embed_size=128,
    window_size=10,
    epochs=5,
    walk_workers=2,
    word2vec_workers=4,
    seed=0,
    use_rejection_sampling=True,
)
model.fit(graph)
embeddings = model.get_embeddings()
```

Ví dụ thể hiện cách cấu hình factory trong `ge/registry.py`; runner thực nghiệm có thể thiết lập thêm các tham số Word2Vec và ghi cấu hình vào kết quả. DeepWalk gốc dùng hierarchical softmax (`hs=1, negative=0`); các so sánh cùng mục tiêu dùng `hs=0, negative=5` cho cả hai kiểu bước đi.

## 5. Đánh giá

### Phân loại nút

Embedding của mỗi node được đưa vào Logistic Regression. Dữ liệu được chia train/test theo các tỷ lệ như 10%, 50% và 90%; báo cáo Micro-F1 và Macro-F1. Có thể đối chiếu với dự đoán lớp đa số và Logistic Regression trên đặc trưng nút thô ở những bộ dữ liệu có đặc trưng.

```python
from ge.evaluate import node_classification

scores = node_classification(
    embeddings,
    labels,
    train_ratios=[0.1, 0.5, 0.9],
    n_runs=10,
    seed=0,
)
```

### Dự đoán liên kết

Hàm `link_prediction` chia một phần cạnh làm tập kiểm tra, huấn luyện embedding lại trên đồ thị đã bỏ các cạnh kiểm tra, lấy mẫu số cạnh âm tương ứng, rồi phân loại cặp cạnh bằng đặc trưng Hadamard. Kết quả gồm ROC-AUC và Average Precision (AP).

### Phát hiện cộng đồng

K-Means phân cụm các embedding với `k` bằng số lớp đã biết. Chất lượng phân cụm được đánh giá bằng Normalized Mutual Information (NMI) và Adjusted Rand Index (ARI). Đây là phép đối chiếu cụm không giám sát với nhãn dùng để đánh giá.

## 6. c
```

Runner `scripts/run_groups23.py` hỗ trợ run ID, ghi log và tiếp tục các công việc đã hoàn thành. `scripts/analysis.py` và `scripts/plot_embeddings.py` dùng embedding/CSV đã lưu để phân tích hoặc vẽ hình, không phải script huấn luyện mô hình mới. Các lệnh chạy chi tiết và phụ thuộc môi trường được ghi trong `README.md`.

## 7. Đầu ra và giới hạn

- `results/` chứa bảng CSV, log theo lần chạy, embedding đã lưu và kết quả phân tích.
- `RESULTS.md` tổng hợp các bảng đánh giá, phân tích và giới hạn của thực nghiệm.
- Kết quả hiện tại dùng ba seed cho nhiều phép so sánh; đây là quy mô nhỏ và độ biến thiên giữa seed cần được xem xét.
- Word2Vec nhiều worker không đảm bảo tái lập bitwise tuyệt đối.
- GraphSAGE chỉ là mốc so sánh trên BlogCatalog và sử dụng đặc trưng nút; cần lưu ý khác biệt đầu vào so với phương pháp embedding chỉ dựa trên cấu trúc.
- Các con số trong báo cáo chỉ áp dụng cho biến thể dữ liệu, cấu hình, seed và giao thức chia tập đã nêu cạnh từng bảng.

## 8. Tóm tắt

Mã nguồn biến mạng xã hội thành các vector nút bằng bước đi ngẫu nhiên và Word2Vec, sau đó đánh giá vector đó trên các nhiệm vụ dự đoán. Điểm tương đồng với một pipeline học máy tổng quát là các bước nạp dữ liệu, tạo biểu diễn, huấn luyện, đánh giá và trực quan hóa. Điểm khác biệt cốt lõi là dự án này nghiên cứu **cấu trúc đồ thị và embedding mạng**, không nghiên cứu chuỗi thời gian tài chính, nhận diện chế độ thị trường hay học chuyển giao.
