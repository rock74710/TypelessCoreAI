# ANE 混合辨識（實驗功能）

此模式需要 Apple Silicon、macOS 27、Breeze 的 15 秒及 30 秒 Core AI 模型，以及本機 ANE 資產。已驗證的環境是 M4 Pro 和 macOS 27.3。ane-native 使用的 Apple 框架可能隨系統版本改變。

公開安裝包包含混合推論介面。本機需提供相容的 ane-native 函式庫和權重。請先確認你有權使用這些資產。

## 準備本機資產

將下列檔案放在 `~/.local/share/typelessmlx/ane-experiment`。只有可信的本機程式和模型才應放入此目錄。

| 路徑 | 內容 |
| --- | --- |
| `front.aimodel` | 前端及前 15 個編碼器層 |
| `tail.aimodel` | 後 16 個編碼器層與解碼器跨注意力的鍵和值 |
| `layer/program.mil`、`layer/weights.bin` | 750 個時間步的第 16 個編碼器層 |
| `libTypelessANE.dylib` | `bridge.cpp` 與本機的 ane-native 函式庫 |
| `speech-recognizer`（選用） | 同版的獨立 helper，用於重用本機已準備的 Core AI 快取 |

`export_hybrid.py` 匯出前端和後端。第一個參數是已套用 `scripts/coreai/breeze.patch` 的 Core AI helper 內 `models/whisper/export.py`。第二個參數是資產目錄。用 Python 3.12 及該匯出器的相依套件執行。測試使用 PyTorch 2.9.0。

`export_layer.py block 750` 從本機 Breeze 模型匯出第 16 層。它需要 NumPy、SciPy 和既定版本的 Breeze 原始權重。把輸出的 `program.mil` 和 `weights.bin` 放入 `layer/`。

用 C++20 編譯 `bridge.cpp`。使用相容的 ane-native 標頭與靜態函式庫，並連結 Foundation、CoreFoundation、IOSurface 和 Objective-C runtime。測試使用 ane-native 版本 `c05cf9f5ba0221e8b86b169046c006ea36a4e622`。

重新開啟 App 後，選擇 Breeze Core AI。模型設定會標示「已設定 ANE 混合辨識（實驗功能）」。短於 30 秒的錄音在 ANE 就緒後會使用混合模式。請對照 `~/Library/Logs/TypelessCoreAI/ane-test.log` 的 `Hybrid transcript completed` 記錄確認路徑。

要停用實驗功能，請先結束 App。將此資產目錄改名，再重新開啟 App。

## 實測

M4 Pro、macOS 27.3 使用兩段約 4 秒的合成繁中音檔。每個模式預熱後各計時 20 次。時間涵蓋從送出音檔到 helper 回傳文字。

| 模式 | P50 | P95 | 工作者啟動至就緒 |
| --- | ---: | ---: | ---: |
| Core AI GPU | 596.3 ms | 666.8 ms | 7.94 s |
| ANE 混合 | 593.2 ms | 722.8 ms | 10.03 s |

兩種模式在這組音檔的文字相同。中位時間接近，混合模式的 P95 增加約 8%。這組測試尚未顯示整體加速，也無法估算真實口語的字元錯誤率。
