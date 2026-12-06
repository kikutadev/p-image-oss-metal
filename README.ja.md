# P-Image-OSS Metal

Apple Silicon向けの独立Rust / Metal画像生成エンジン。

[English](README.md)

独立したソース公開候補です。モデル重み・生成サンプル画像は同梱していません。

## 特徴

- テキストエンコーダー、拡散Transformer、VAEをモデル専用Metalカーネルで実行。重みのストリーミングとバッファ管理も独自実装。
- BF16・G64 Q4推論、8ステップ生成、潜在表現からの高解像度化、ローカルギャラリー。
- 推論のビルドにMLX、PyTorch、Python、Node.js、CMakeは不要。モデルのダウンロードにはHugging Face CLIを使用。
- 実測結果に基づく設定比較をCLIとGUIに搭載。実験的な設定は区別して表示。

## 実測性能

![4MP生成の実測](assets/native-performance.ja.svg)

M1 Max・ユニファイドメモリ32GiB。プロンプトからPNGまでの生成時間です。

| 設定 | 解像度 | 生成時間 | ピーク物理メモリ | ピークRSS | DiT重み |
| --- | --- | ---: | ---: | ---: | ---: |
| Quality (BF16) | 1664 × 2432 | 351.04秒 | 2.33 GiB | 4.78 GiB | 37.69 GiB |
| Compact (Q4) | 1664 × 2432 | 311.15秒 | 2.36 GiB | 4.77 GiB | 10.86 GiB |
| BF16作品 | 3456 × 2304 | 920.32秒 | 3.26 GiB | 5.04 GiB | 37.69 GiB |

4MPは各精度の過去の基準PNG・latentと完全一致しました。Q4とBF16間は一致せず、輝度SSIMは0.703です。8MPは別プロンプト・seedで、他の作業が並行した測定です。これらは同じ独立エンジンの過去の実測であり、この公開候補での再測定や厳密な速度比較ではありません。プロセスのメモリはMac全体やGPU全体の使用量ではなく、DiT重み容量には他のモデルを含みません。

[詳細な測定根拠](docs/benchmarks.md)

## インストール

Apple Silicon Mac、Rust安定版（2024 edition対応）、macOS開発ツール、モデル取得用のHugging Face CLI（`hf`）が必要です。37.69GiBのBF16 DiTとテキスト・VAEの保存容量を確保してください。

ソースのチェックアウト先で実行します。

```sh
cargo install --path . --locked
p-image-oss-metal --version
p-image-oss-metal setup --accept-license
p-image-oss-metal status
p-image-oss-metal generate "A snowy forest" --preset quality --size 1664x2432 --seed 42 -o forest.png
```

モデルライセンスを読んでから同意してください。固定リビジョンのBF16を取得します。必要に応じて`P_IMAGE_HF_CLI`で実行ファイルを指定できます。モデルの既定保存先はMetal専用のApplication Support内です。既存の互換モデルは`P_IMAGE_MODEL_DIR`または`--model-dir DIR`で利用できます。`setup --verify-only`はファイルと主要な投影層を検査します。

**Q4について：** `p-image-oss-metal setup --model q4 --accept-license` でBF16からG64 Q4へローカル変換します。元のBF16は保持します。既存の互換G64チェックポイントも利用できます。ローカルの公式BF16からの全量変換は167.98秒、既存Q4の947テンソルすべてと型・形状・データが完全一致しました。ピーク物理メモリ0.82GiB、RSS 10.38GiB（ファイルマッピングを含む）。[測定根拠](assets/independent-metal-q4-conversion.json)。

## GUI・CLI

```sh
p-image-oss-metal ui
p-image-oss-metal presets
p-image-oss-metal benchmarks
p-image-oss-metal gallery list
```

GUIはループバック上で起動し、画像生成・進捗・キャンセル・ギャラリー・実測設定比較・latent高解像度化を利用できます。

```sh
p-image-oss-metal generate "A snowy forest" --preset quality --save-latent
p-image-oss-metal refine GALLERY_ID "A snowy forest" --preset quality --scale 2 --steps 1
```

QualityとCompactは4MP完走済み。Speed（GPU Q4プリフェッチ）は最新の完走検証が未完了、Draft（残差再利用）は出力が変化するため、ともに実験扱いです。任意画像の編集・参照画像エンコードには未対応です。

## ライセンス

コードは[MIT](LICENSE)。参照したコードの表記は[third-party notices](third-party/NOTICE.md)を参照してください。

モデル・変換・生成物は[P-Image-OSSのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE)と[Comfyチェックポイントのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/blob/177745a635feb2f0adf3db3693297cb63fea3dda/LICENSE)に従います。地域・用途の制限を含みます。
