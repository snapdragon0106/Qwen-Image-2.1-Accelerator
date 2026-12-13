# Qwen Image 2.1 Radeon版

[English](README.md) · [実測と検証方法](BENCHMARKS.md) · [開発への参加](CONTRIBUTING.md)

画像生成と参照画像の編集に対応する ComfyUI 拡張です。Windows 11 と Radeon RX 9060 XT 16GB で検証したベータ版です。[NVIDIA CUDA・Intel XPU・Linux の導入手順](PLATFORMS.md)も用意しました。これらの環境でのGPU生成は実機未検証です。

ComfyUI の Python 環境で `python launch.py --device cuda --probe` または `python launch.py --device xpu --probe` を実行すると、モデルなしでデバイスと演算を確認できます。Linux では `./start-linux.sh --probe` で確認し、`./start-linux.sh` で起動します。ComfyUI が隣のフォルダーにない場合は環境変数 `COMFYUI_DIR` に絶対パスを指定してください。

1. ComfyUI と ComfyUI-GGUF で Qwen Image 2.1 が生成できる環境を用意します。モデルは同梱していません。拡張のフォルダー名は `custom_nodes/ComfyUI-GGUF` にします。
2. [配布ページ](https://github.com/snapdragon0106/qwen-image-21-radeon/releases)からソースの ZIP を取得し、展開したフォルダーを `ComfyUI_windows_portable` と同じ階層に置きます。
3. 既存の生成が完了してから通常版を閉じ、`Start-QwenImage-Fast.cmd` を実行します。パッケージの追加や既存ファイルの置換は不要です。
4. [ComfyUI](http://127.0.0.1:8188/) に workflows 内の `qwen21_normal.json` または `qwen21_image_edit.json` を読み込みます。各ローダーで手元のモデルを選び、編集時は参照画像を指定します。
5. 実行後にコンソールの `[Q21]` とデコーダー名を確認します。生成完了後に Ctrl+C で終了し、従来の起動方法で通常版に戻せます。

共有環境で画像特徴の再利用を止めるには、起動前に `Q21_VISION_CACHE=0` を設定してください。条件によって最適化が無効になる場合があります。画素一致は検証した画像に限ります。

本プロジェクトのライセンスは [GPL-3.0-only](LICENSE) です。依存ソフトとモデルにはそれぞれの利用条件があります。
