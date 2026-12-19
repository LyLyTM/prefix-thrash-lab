# prefix-thrash-lab

Mô phỏng đồ chơi của **prefix-cache thrashing** trong serving LLM agent
(arXiv:2612.29390, *Prefix-Cache Thrashing: Stability Limits and Admission
Control in LLM Agent Serving*, nộp 17/12/2026).

Ý tưởng của bài báo: agent nhiều lượt gửi lại context dài dựa vào prefix
cache. Khi tải vượt thông lượng all-miss, hệ cần hit rate cao mới ổn định,
nhưng chính quá tải làm hit biến mất — hàng đợi phình, prefix bị evict trong
lúc chờ, chi phí prefill tăng, sụp đổ tự củng cố. Bài báo chứng minh ngưỡng
ổn định đúng bằng năng lực all-miss bất kể chi phí hit, và admission control
(cap phiên đồng thời cỡ pool cache) ngăn thrashing. Tác giả công bố (chưa tự
tái lập ở đây): surge 200 phiên/1 phút thrashing gần không hit 30/30 run,
latency trung vị ×20,8–35,4, biên hồi phục 1,0055× năng lực all-miss, escape
routing theo tải sụp cả 4 replica.

## Mô hình ở đây

Mô phỏng sự kiện rời rạc thuần Python. Phiên agent đến theo Poisson, chạy
16 lượt; lượt r gửi lại context 16 + 4r block (trung bình 46 block), giữa các
lượt "nghĩ" (gọi tool) thời gian mũ trung bình 200. Một server FCFS; phục vụ
một lượt tốn `miss·1,0 + hit·0,02`, hit là độ dài prefix còn resident trong
cache LRU theo block dung lượng C = 1024 block. Tra cứu cache lúc *bắt đầu*
phục vụ — thời gian nằm hàng đợi đủ để prefix bị phiên khác evict, đúng cơ
chế sụp đổ tự củng cố. Tải đo bằng bội số của **năng lực all-miss**
(1 phiên tốn 736 đơn vị server nếu miss toàn bộ; hit hoàn hảo chỉ 89,2, tức
năng lực hit gấp 8,25×). Trung bình 4–8 seed/ô, chân trời 60.000 đơn vị thời
gian. Số dưới đây là số mô phỏng đồ chơi, không phải số của bài báo.

Chỉ số: **hit** tỉ lệ block context trúng cache (trần lý thuyết 0,897 — block
mới luôn miss); **med** latency trung vị một lượt (sẵn sàng → xong);
**sess** thời gian phiên trung vị (đến → xong, gồm chờ admission);
**done** phiên hoàn thành sau warmup; **cliff** tải lớn nhất còn giữ
hit ≥ 90% trần.

## Phát hiện chính

- **Vách đá thật, và nó không nằm ở năng lực all-miss — nó nằm ở dấu chân
  cache.** Tải 0,5–3,0× all-miss: hit 0,897, med latency 5, hàng đợi ~0.
  3,25× hit tụt 0,806, p99 nhảy 27 → 1.258; 4× hit 0,461 med 1.838; 6× hit
  0,000 med 6.584 (×1.300), done 178 → 15. Cliff đo được 3,55×. Dự đoán dấu
  chân (phiên đồng thời theo Little × context trung bình = C) cho 5,12×;
  cliff thật ≈ 0,65–0,7× dự đoán đó ở mọi C/think đã thử, và bị chặn trên bởi
  năng lực hit (C = 4096: cliff 8,24 ≈ trần 8,25). Ngưỡng "đúng bằng
  all-miss" của bài báo chỉ xuất hiện khi cache nhỏ/think dài: C = 256 cliff
  0,62× (dưới cả all-miss vẫn sụp), think = 800 cliff 1,26×. **Ngưỡng ổn
  định là hàm của C/(context × thời gian nghĩ), không phải hằng số của
  server.**
- **Song ổn định (bistability) là phần đáng sợ nhất.** Hệ khởi động sạch ổn
  định tới 3,55×, nhưng một khi đã thrashing (6× tới t = 8.000 rồi hạ tải),
  hạ về 2× hay 3× hit muộn vẫn kẹt 0,224, hàng đợi 119–153 — không tự hồi.
  Chỉ hạ dưới ~0,8× all-miss mới hồi (0,75×: hit muộn 0,672; 0,9×: 0,448).
  Ngưỡng hồi phục nằm *dưới* năng lực all-miss, cùng chiều biên 1,0055× của
  bài báo: vùng 0,8–3,55× là vùng hai trạng thái — cùng một tải, hệ sống
  hay chết tuỳ lịch sử. Hệ quả vận hành: giảm tải về mức "trước đây vẫn ổn"
  không cứu được hệ đã sụp.
- **Một burst nhỏ cũng giết hệ vĩnh viễn nếu không admission.** Nền tải
  1,5× (thoải mái) + burst 60 phiên trong 1.000 đơn vị: hit → 0,000, hàng
  đợi cuối 147, sess trung vị 52.294. Burst 120/240: done = 0. Với cap 16:
  hit 0,897–0,899 mọi burst, hàng đợi cuối 0. Burst không cần duy trì quá
  tải — nó chỉ cần đẩy hệ qua vách đá một lần, song ổn định giữ nó ở phía
  chết.
- **Cap đồng thời cứu toàn diện, và cap tối ưu ≈ 0,9·C/context trung bình.**
  Ở tải 6×: không cap hit 0/done 15; cap 20 (oracle brute-force) hit 0,892,
  sess 10.712, done 283 (gấp 19×); cap 24 bắt đầu trượt (hit 0,788), cap 32
  thrashing trở lại (0,075). Oracle cap theo C: 256→8, 512→12, 1024→20,
  2048→32, so C/46 = 5,6/11,1/22,3/44,5 — quy tắc "cap cỡ pool" của bài báo
  đúng ở bậc độ lớn, hệ số ~0,9 (cache nhỏ thì cap được phép vượt C/context
  vì context đầu phiên ngắn hơn trung bình). Thuế admission ở tải thấp gần
  như bằng không nếu cap ≥ 12 (sess 3.063–3.066 như không cap ở 1,5×); cap 4
  thì sess ×4,1.
- **Pause là admission giả.** Tạm dừng lượt tiếp theo khi hàng đợi dài
  (q > 4 hoặc q > 16): hit 0,135/0,097, done 15 — ngang không làm gì. Pause
  không giảm dấu chân cache: prefix của phiên bị pause vẫn bị evict trong
  lúc chờ, nên khi quay lại vẫn miss toàn bộ. Shedding (từ chối phiên mới
  quá cap) cho sess tốt nhất (3.095 ở shed16) nhưng từ chối 202 phiên; cap
  giữ mọi phiên, done cao hơn (230–283 vs 212). Ba chính sách bài báo liệt
  kê không ngang nhau: chỉ cap/shedding giảm được số prefix tranh cache.
- **FIFO thắng LRU gần vách đá — ngược trực giác cache.** Ở 3,5×: FIFO hit
  0,884/med 6/done 200 vs LRU 0,831/15/184; ở 4,5×: 0,373/2.272/79 vs
  0,239/2.957/46 (8 seed). Random ở giữa. Cơ chế: LRU refresh stamp mỗi lượt
  nên phiên mới đến liên tục "trẻ hoá" và evict prefix của phiên đang chờ
  lượt sau; FIFO bảo vệ phiên đến trước theo tuổi nhập cache — đúng thứ tự
  phiên sẽ hoàn thành. Dưới thrashing, chính sách eviction tốt là chính
  sách bảo vệ phiên già, không phải phiên vừa chạm.
- **Escape routing lan truyền sụp đổ, chia cache còn tệ hơn.** 4 replica
  cache đầy 1024 mỗi cái, tải 5×: pinned hit 0,209/done 158, least-loaded
  hit 0,000/done 70 — route sang replica rảnh mang theo prefix miss toàn bộ
  và đầu độc cache của nó, đúng hiện tượng bài báo báo. Chia tổng cache
  (256/replica) thì cả hai routing thrashing ngay từ 3× (hit 0,000).
- **Ưu tiên phiên ngắn giữ hit nhưng bỏ đói phiên dài tới chết.** Short-first
  (ít lượt đã xong trước) ở 4×: hit 0,757/med 27 vs FCFS 0,461/1.838 — trông
  như cứu được. Ở 6×: hit 0,653 nhưng done = 0: phiên gần xong không bao giờ
  được phục vụ, hệ bận rộn vĩnh viễn mà không hoàn thành phiên nào. Hit
  rate và latency lượt là chỉ số nói dối dưới scheduling ưu tiên; phải đo
  done.
- **Chi tiết phụ:** chi phí hit c_hit 0 → 0,5 hạ cliff 3,10 → 1,63 (chi phí
  hit không vô hình như định lý ngưỡng all-miss gợi ý — nó ăn vào ngân sách
  dấu chân qua thời gian phục vụ); decode cố định 20/lượt hạ cliff
  3,55 → 2,18 cùng cơ chế; context tăng nhanh (delta 16) cliff 2,18, tăng
  chậm (delta 1) 4,29; phiên ngắn R = 4 cliff 2,64, R = 32 cliff 2,73 —
  phiên dài không tự bảo vệ. Prefix hệ thống dùng chung cứu tuyến tính một
  phần: shared 16/16 block ở 6× hit 0,453/done 42 (vs 0/15) nhưng không
  ngăn thrashing phần riêng.

## Giới hạn

Một server (trừ bảng replica), prefill là toàn bộ chi phí (decode chỉ là
hằng số cộng thêm), prefix của một phiên evict theo segment nguyên khối
(không evict từng block lẻ trong prefix), think time mũ độc lập, không có
batching/continuous batching, không chia sẻ prefix giữa phiên trừ bảng
shared. Cliff tuyệt đối phụ thuộc tham số; các quan hệ (dấu chân, song ổn
định, cap ≈ C/context, pause vô dụng, FIFO > LRU gần vách) là phần đáng
mang đi.

## Chạy

```bash
PYTHONPATH=. python3 -m unittest discover -s tests   # 19 test
PYTHONPATH=. python3 benchmarks/bench_prefix_thrash.py  # 16 bảng, ~40 giây
```

## English summary

Toy discrete-event simulation of prefix-cache thrashing in multi-turn LLM
agent serving (arXiv:2612.29390). The stability cliff sits at ~3.55x
all-miss capacity for the default parameters and tracks the cache footprint
(concurrency x context vs cache size, ~0.65x the Little's-law prediction),
not all-miss capacity itself; the paper's all-miss threshold only appears
with small caches or long think times. The system is bistable: once
thrashing, load must drop below ~0.8x all-miss to recover, and a single
60-session burst on a comfortable 1.5x base load kills it permanently
without admission control. A concurrency cap near 0.9*C/mean-context
restores full hit rate and 19x completions at 6x load; pausing rounds does
nothing (prefixes still get evicted while paused); shedding minimizes
session time but rejects. FIFO eviction beats LRU near the cliff, escape
routing spreads the collapse across replicas, and short-first scheduling
preserves hit rate while starving every session to zero completions.
