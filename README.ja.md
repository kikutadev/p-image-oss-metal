# P-Image-OSS Metal

Apple Silicon向けの独立Rust / Metal画像生成エンジン。

[English](README.md)

**公開候補：** 配布条件の確認中です。モデルライセンスに生成物の表示・配布地域の制限があるため、生成作品は同梱していません。

## 特徴

- テキストエンコーダー、拡散Transformer、VAEをモデル専用Metalカーネルで実行。重みのストリーミングとバッファ管理も独自実装。
- BF16・G64 Q4推論、8ステップ生成、潜在表現からの高解像度化、ローカルギャラリー。
- 推論のビルドにMLX、PyTorch、Python、Node.js、CMakeは不要。モデルのダウンロードにはHugging Face CLIを使用。
- 実測結果に基づく設定比較をCLIとGUIに搭載。実験的な設定は区別して表示。

## 実測性能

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

**Q4について：** 既存のG64 affine Q4チェックポイントは利用できますが、独立したQ4変換器は未実装です。現状、単体で導入できるのはBF16です。モデル重みは同梱しません。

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

モデル・変換・生成物は[P-Image-OSSのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE)と[Comfyチェックポイントのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/blob/177745a635feb2f0adf3db3693297cb63fea3dda/LICENSE)に従います。米国・EU・英国・韓国は許諾対象外で、第V条4項は生成物の表示・配布も対象地域内に制限しています。このモデル専用エンジン自体がMiniMax H3 Worksに該当するかは公開前に別途確認が必要です。モデルの権利を本リポジトリから許諾することはありません。
