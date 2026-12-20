# 快要倒下的邊界，網路估得準嗎？

深度強化學習及其應用 Unit 6（DQN）每週問題的延伸實驗：CartPole 的價值在快要倒下的邊界會突然跳一下，ReLU 網路能不能估準？

網頁：https://hcajl.github.io/cartpole-cliff/

- `index.html`、`viz.js`：互動式網頁（CartPole 動畫、可點的狀態平面、可拖動的切面）
- `grid.bin`、`grid.json`：網頁用的真正價值與網路估計
- `code/`：模擬、搜尋、訓練和畫圖的程式，以及 `metrics_final.json`，執行順序見 `code/README.md`
