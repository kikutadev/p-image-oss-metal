# P-Image-OSS Metal

![8MP BF16：DiT重み37.69 GiB、ピーク物理メモリ3.26 GiB。Q4 Low Memoryの4MP生成は1.71 GiB](assets/readme-hero.ja.svg)

重みを順次読み込むApple Silicon向けのRust / Metal画像生成エンジンです。

[English](README.md) · [インストール](#インストール) · [計測の詳細](docs/benchmarks.md) · [開発ガイド](docs/DEVELOPMENT.md)

## メモリと生成速度

![4MP・8MP生成の物理メモリ、RSS、生成時間](assets/native-performance.ja.svg)

![MLX版とMetal版のピーク物理メモリ・RSS・生成時間の比較](assets/readme-mlx.ja.svg)

4MPの比較は同一負荷ではありません。Low Memoryはリクエスト時間、MLX・Metal Fastは経過時間です。GPU競合時のMetal Fastは352.52秒でした。

[測定条件・出力の比較・再現手順](docs/benchmarks.md)

## 独自推論エンジン

![テキストエンコーダー、拡散Transformer、VAE、重みの読み込み](assets/readme-engine.ja.svg)

[ソース構成とGPUカーネルの実装](docs/DEVELOPMENT.md#source-layout)

## ローカルGUI

[![実測結果を比較して設定を選ぶ画面](assets/native-gui-benchmarks-detail.png)](assets/native-gui-benchmarks.png)

ブラウザから画像生成、キャンセル、ギャラリー管理、設定の選択、保存したlatentからの高解像度化ができます。GUIはループバックでのみ動作します。掲載した画面は以前のバージョンです。

## インストール

Apple Silicon · macOS 14以降（Metal Shading Language 3.1） · Rust安定版（2024 edition対応） · macOS開発ツール · [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)

モデル一式に約52 GiB、Q4への変換に追加で約11 GiBと、ダウンロード・ビルド用の空き容量が必要です。[モデルライセンス](#ライセンス)を確認してから実行してください。

```sh
git clone https://github.com/kikutadev/p-image-oss-metal.git
cd p-image-oss-metal
cargo install --path . --locked
p-image-oss-metal setup --model q4 --accept-license
p-image-oss-metal setup --model q4 --verify-only
p-image-oss-metal ui
```

GUIでは Q4 Fast または Q4 Low Memory を選べます。セットアップでは固定リビジョンのBF16を取得し、元の重みを残したままQ4に変換します。BF16のみ使う場合は `setup --model bf16 --accept-license` を実行してください。既存の互換モデルは `P_IMAGE_MODEL_DIR` または `--model-dir DIR` で指定できます。`hf` がPATHにない場合は `P_IMAGE_HF_CLI` で指定できます。

## CLI

```sh
p-image-oss-metal generate "A snowy forest" --preset q4-fast --size 1664x2432 --seed 42 -o forest.png
p-image-oss-metal presets
p-image-oss-metal benchmarks
p-image-oss-metal gallery list
```

latentを保存して、より大きな画像に描き込みます。

```sh
p-image-oss-metal generate "A snowy forest" --preset bf16 --save-latent
p-image-oss-metal refine GALLERY_ID "A snowy forest" --preset bf16 --scale 2 --steps 1
```

BF16 Reuseは出力が変わる実験設定です。任意画像の編集や参照画像のエンコードには対応していません。重いGPU処理が競合すると生成が中断される場合があります。

## 開発

[開発ガイド](docs/DEVELOPMENT.md) · [開発への参加](CONTRIBUTING.md) · [計測データ](docs/benchmarks.md)

## ライセンス

コード：[MIT](LICENSE) · [第三者コードの表記](third-party/NOTICE.md)

モデルは別途ダウンロードします。モデル・変換・生成物には、地域・用途の制限を含む[P-Image-OSSのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE)と[Comfyチェックポイントのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/blob/177745a635feb2f0adf3db3693297cb63fea3dda/LICENSE)が適用されます。
