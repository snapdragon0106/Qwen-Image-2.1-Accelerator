# Qwen Image 2.1 Radeon版

[English](README.md) · [実測と検証方法](BENCHMARKS.md) · [開発への参加](CONTRIBUTING.md)

画像生成と参照画像の編集に対応する ComfyUI 拡張です。Windows 11 と Radeon RX 9060 XT 16GB で検証したベータ版です。[NVIDIA CUDA・Intel XPU・Linux の導入手順](PLATFORMS.md)も用意しました。これらの環境でのGPU生成は実機未検証です。

ComfyUI の Python 環境で `python launch.py --device cuda --probe` または `python launch.py --device xpu --probe` を実行すると、モデルなしでデバイスと演算を確認できます。Linux では `./start-linux.sh --probe` で確認し、`./start-linux.sh` で起動します。ComfyUI が隣のフォルダーにない場合は環境変数 `COMFYUI_DIR` に絶対パスを指定してください。

1. ComfyUI と ComfyUI-GGUF で Qwen Image 2.1 が生成できる環境を用意します。モデルは同梱していません。拡張のフォルダー名は `custom_nodes/ComfyUI-GGUF` にします。
2. [v0.3.0-beta.3 の ZIP](https://github.com/snapdragon0106/qwen-image-21-radeon/archive/refs/tags/v0.3.0-beta.3.zip) をダウンロードし、展開したフォルダーを `ComfyUI_windows_portable` と同じ階層に置きます。Beta 3 は CFG 4 などの参照編集にも Radeon 向けの最適化を適用します。長い指示文への対応、Q8_0 の高速化と BF16 の直接読み込みも含みます。
3. 既存の生成が完了してから通常版を閉じ、`Start-QwenImage-Fast.cmd` を実行します。パッケージの追加や既存ファイルの置換は不要です。
4. [ComfyUI](http://127.0.0.1:8188/) に workflows 内の `qwen21_normal.json` または `qwen21_image_edit.json` を読み込みます。各ローダーで手元のモデルを選び、編集時は参照画像を指定します。
5. 実行後にコンソールの `[Q21]` とデコーダー名を確認します。生成完了後に Ctrl+C で終了し、従来の起動方法で通常版に戻せます。

共有環境で画像特徴の再利用を止めるには、起動前に `Q21_VISION_CACHE=0` を設定してください。条件によって最適化が無効になる場合があります。画素一致は検証した画像に限ります。

## 大きいモデルを使う

`UnetLoaderGGUF` で Q4_K_M、Q8_0、BF16 のファイルを選びます。テキストエンコーダーと VAE は同じものを使えます。Q8_0 の重みを HIP または PyTorch で展開し、BF16 は既存のメモリから直接読み取ります。

検証済みの Windows 版 Radeon 16 GB 環境では、Euler / simple の標準サンプラーに直接接続すると、VRAM の使用量に応じて GPU に置く重みの量を調整します。参照編集では計算用に多めの空きを残します。`loaded partially` と `[Q21] Denoiser weights` が表示された場合は、必要な層をメインメモリから転送しています。転送が増えると生成に時間がかかります。

負の条件を省くのは CFG 1 のときだけです。`[Q21] Direct CFG=4, encoding both` は、正負の指示を個別に処理していることを示します。共通の参照画像から抽出した特徴は再利用できます。`SaveImageAdvanced` に対応し、出力に関係しない枝を残しても最適化を適用できます。正負の条件処理と、モデル読み込みを含むサンプリングの所要時間をログに表示します。

環境変数 `Q21_RESIDENT_GIB` の既定値は `auto` です。正の数値で重みの予算を GiB 単位で指定できます。`0` にすると ComfyUI 標準のメモリ管理に戻ります。詳細は[メモリ設定と検証方法](PLATFORMS.md#gguf-memory-controls)を参照してください。

本プロジェクトのライセンスは [GPL-3.0-only](LICENSE) です。依存ソフトとモデルにはそれぞれの利用条件があります。
