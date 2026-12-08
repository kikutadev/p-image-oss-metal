# P-Image-OSS Metal

**Apple Silicon向け、MLX・metal-rs不要のRust / Metal画像生成エンジン。**

M1 Maxで4MPのQ4 Fast生成を199.47秒で実行した実績があります。Q4 Low Memoryは同じ入力でピーク物理メモリ1.71 GiBを記録し、Q4の出力も完全に一致しました。いずれも過去の実測値で、必要RAM容量を示すものではありません。

[English](README.md)

モデル重みは別途ダウンロードします。

[インストール](#インストール) · [実測性能](#実測性能) · [開発](#開発)

## 特徴

- テキストエンコーダー、拡散Transformer、VAEをモデル専用Metalカーネルで実行。重みのストリーミングとバッファ管理も独自実装。
- BF16・G64 Q4推論、8ステップ生成、潜在表現からの高解像度化、ローカルギャラリー。
- 推論のビルドにMLX、PyTorch、Python、Node.js、CMakeは不要。モデルのダウンロードにはHugging Face CLIを使用。
- 実測結果に基づく設定比較をCLIとGUIに搭載。実験的な設定は区別して表示。


## 実測性能

![4MP生成の実測](assets/native-performance.ja.svg)

M1 Max・ユニファイドメモリ32GiB。各計測時点のプロンプトからPNGまでの実測値です。

| 設定 | 解像度 | 生成時間 | ピーク物理メモリ | ピークRSS | DiT重み |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 | 1664 × 2432 | 351.04秒 | 2.33 GiB | 4.78 GiB | 37.69 GiB |
| Q4 Fast (SIMD fragments) | 1664 × 2432 | 199.47秒 | 2.37 GiB | 2.08 GiB | 10.86 GiB |
| Q4 Low Memory (GPU先読み) | 1664 × 2432 | 258.70秒 | 1.71 GiB | 0.81 GiB | 10.86 GiB |
| Q4 Fast (8MP) | 3456 × 2304 | 471.57秒 | 3.15 GiB | 2.17 GiB | 10.86 GiB |
| BF16作品 | 3456 × 2304 | 920.32秒 | 3.26 GiB | 5.04 GiB | 37.69 GiB |

同一4MP入力の実測。Q4 Fast・Q4 Low MemoryはVAE読み込み改善後、BF16は改善前の計測です。異なる実行環境・負荷の測定値を含みます。Q4 FastとQ4 Low Memoryは同じQ4基準PNG・latentに一致します。BF16との輝度SSIMは0.703です。物理メモリはmacOSのメモリ負担、RSSは再読込可能なファイルページも含む値です。DiT重みはストレージ容量です。[測定条件・再現手順・品質比較](docs/benchmarks.md)

**MLX版との比較（同一4MP・Q4）:** MLX 237.70秒、別セッションのMetal 191.24秒（観測速度1.24倍）。他のGPU処理並行時のMetalは352.52秒。MLX基準との輝度SSIMは0.975。同一負荷での比較ではありません。[詳細](docs/benchmarks.md#current-4mp-metal-vs-mlx)

**8MP・Q4:** MLX 516.82秒、Metal 478.27秒（経過時間7.5%短縮）。既知の競合生成は検出されず。SSIM 0.859、構図の一部に差があります。[詳細](docs/benchmarks.md#8mp-metal-vs-mlx)

4MP・8MPのQ4 Fastは独自Metal接続層での計測です。個別カーネルの改善結果は[カーネルベンチマーク](docs/benchmarks.md#qualified-wide-n-production-fragment-kernel)にまとめています。

## 実際の設定比較画面

![Metal版の実測比較GUI](assets/native-gui-benchmarks.png)

解像度別の実測を速度・物理メモリ・RSS・基準画像とのSSIM・DiT重み容量で比較し、その設定を適用できます。数値は計測済みの条件のみ。

## インストール

macOS 14以降のApple Silicon Mac（Metal Shading Language 3.1）、Rust安定版（2024 edition対応）、macOS開発ツール、モデル取得用のHugging Face CLI（`hf`）が必要です。モデル一式に約52GiB、Q4変換には追加で約11GiBと、ダウンロード・ビルド用の作業容量を確保してください。

[モデルライセンス](#ライセンス)を確認し、必要なら[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)を導入してから実行します。

```sh
git clone https://github.com/kikutadev/p-image-oss-metal.git
cd p-image-oss-metal
cargo install --path . --locked
p-image-oss-metal setup --model q4 --accept-license
p-image-oss-metal setup --model q4 --verify-only
p-image-oss-metal ui
```

GUIのInference Modeで **Q4 Fast** または **Q4 Low Memory** を選択します。固定リビジョンのBF16を取得します。必要に応じて`P_IMAGE_HF_CLI`で実行ファイルを指定できます。モデルの既定保存先はMetal専用のApplication Support内です。既存の互換モデルは`P_IMAGE_MODEL_DIR`または`--model-dir DIR`で利用できます。`setup --verify-only`はファイルと主要な投影層を検査します。

**Q4について：** `p-image-oss-metal setup --model q4 --accept-license` でBF16からG64 Q4へローカル変換します。元のBF16は保持します。BF16のみを使う場合は `setup --model bf16 --accept-license` を実行してください。既存の互換G64チェックポイントも利用できます。[変換の実測と再現方法](docs/benchmarks.md)。

## GUI・CLI

```sh
p-image-oss-metal generate "A snowy forest" --preset q4-fast --size 1664x2432 --seed 42 -o forest.png
p-image-oss-metal presets
p-image-oss-metal benchmarks
p-image-oss-metal gallery list
```

GUIはループバック上で起動し、画像生成・進捗・キャンセル・ギャラリー・実測設定比較・latent高解像度化を利用できます。

```sh
p-image-oss-metal generate "A snowy forest" --preset bf16 --save-latent
p-image-oss-metal refine GALLERY_ID "A snowy forest" --preset bf16 --scale 2 --steps 1
```

BF16は元の重み精度を維持し、Q4 FastはQ4 SIMD fragment行列演算・常駐なし（新規生成・生成済み画像の拡大・描き込み対応）、Q4 Low Memoryは物理メモリを抑えたGPU先読みQ4です。Q4 FastとQ4 Low Memoryは同一のQ4出力を確認済み。Customでは各性能オプションを個別に設定できます。BF16 Reuse（残差再利用）は出力が変わる実験設定です。任意画像の編集・参照画像エンコードには未対応です。重いGPU処理を同時に実行するとMetalが生成を中断することがあります。

## 開発

[開発ガイド](docs/DEVELOPMENT.md) にソース構成、回帰テスト、ベンチマークの再現手順をまとめています。開発への参加方法は [CONTRIBUTING.md](CONTRIBUTING.md) を参照してください。

## ライセンス

コードは[MIT](LICENSE)。参照したコードの表記は[third-party notices](third-party/NOTICE.md)を参照してください。

モデル・変換・生成物は[P-Image-OSSのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE)と[Comfyチェックポイントのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/blob/177745a635feb2f0adf3db3693297cb63fea3dda/LICENSE)に従います。地域・用途の制限を含みます。
