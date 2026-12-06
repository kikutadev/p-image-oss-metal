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
| Speed (Q4融合・8層常駐) | 1664 × 2432 | 241.65秒 | 8.10 GiB | 7.80 GiB | 10.86 GiB |
| Compact (Q4 GPU先読み) | 1664 × 2432 | 260.30秒 | 1.71 GiB | 4.95 GiB | 10.86 GiB |
| BF16作品 | 3456 × 2304 | 920.32秒 | 3.26 GiB | 5.04 GiB | 37.69 GiB |

SpeedとCompactを同一実行ファイル・プロンプト・seed・復元設定で連続計測（各1回）し、Speedは7.16%短縮（メモリ増加）、両方のPNG・latentが過去のQ4基準と完全一致しました。BF16との輝度SSIMは0.703です。Qualityと8MPは抽出前の同一エンジンの過去測定。GPU負荷が変動したため、速度順位は保証しません。プロセスのメモリはMac全体やGPU全体の使用量ではなく、DiT重み容量には他のモデルを含みません。

現行Metal版のGUIからQualityも4MP・8ステップで完走し、旧BF16基準PNG・latentに完全一致しました。H3/Anima競合下で655.37秒、物理メモリ2.34 GiB、RSS 4.78 GiB。上の351.04秒は過去の参考値です。8MP Speedの検証はメモリ競合でキャンセルし、完走値は未計測です。

[詳細な測定根拠](docs/benchmarks.md)

## 実際の設定比較画面

![Metal版の実測比較GUI](assets/native-gui-benchmarks.png)

解像度別の実測を速度・物理メモリ・RSS・基準画像とのSSIM・DiT重み容量で比較し、その設定を適用できます。数値は計測済みの条件のみ。スクリーンショットは現行のMetal版で、生成作品は含めていません。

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

QualityはBF16、SpeedはQ4融合CPU準備・8層常駐（新規生成用）、Compactは物理メモリを抑えたGPU先読みQ4です。SpeedとCompactは同一のQ4出力を確認済み。過去と今回の測定で速度順位が変わるため、実測を参照してください。Draft（残差再利用）は出力が変わる実験設定です。任意画像の編集・参照画像エンコードには未対応です。

## ライセンス

コードは[MIT](LICENSE)。参照したコードの表記は[third-party notices](third-party/NOTICE.md)を参照してください。

モデル・変換・生成物は[P-Image-OSSのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE)と[Comfyチェックポイントのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/blob/177745a635feb2f0adf3db3693297cb63fea3dda/LICENSE)に従います。地域・用途の制限を含みます。
