# CartPole 懸崖實驗：程式與數字

需要 gcc、Python 3、numpy、torch、matplotlib；ctrl_search.py 另外需要 gymnasium。

1. `python3 ctrl_search.py`（可略過）：找一個能平衡 CartPole 的線性控制器，surv.c 用的係數 0.5、5、1 就是這裡找到的。
2. `gcc -O3 -o surv surv.c -lm`：編譯「最多能撐幾步」的搜尋程式。輸入一行四個數字（位置、速度、角度、角速度），輸出推左和推右各能撐幾步，上限 200 步。例如 `echo "0 0 0.209 0" | ./surv 200 10` 會印出 `2 200`。
3. `python3 fit2.py`：算出 401 × 401 格的真正 Q 值（data2.npz），並訓練每層 16、64、256 個神經元的 QNetwork，以及輸入正規化的每層 64 個神經元網路（2 核心 CPU 約 2 分鐘）。
4. `python3 analyze2.py`：整個切面（角速度 −2.5 到 2.5）的指標。
5. `python3 figs.py`：四張圖，以及只看角速度 −2 到 2 的指標 metrics_final.json（網頁上的數字都來自這個檔）。

surv.c 前 10 步窮舉、之後接控制器，所以「撐滿 200 步」是下界，「8 步內倒下」是窮舉的結果。網路是用真正的 Q 值做監督式回歸，不是 DQN 訓練。每種設定只用一個隨機種子（0）。
