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
| Speed (Q4タイル配置・共有FP32 Attention) | 1664 × 2432 | 256.29秒 | 2.35 GiB | 4.95 GiB | 10.86 GiB |
| Compact (Q4 GPU先読み) | 1664 × 2432 | 260.30秒 | 1.71 GiB | 4.95 GiB | 10.86 GiB |
| BF16作品 | 3456 × 2304 | 920.32秒 | 3.26 GiB | 5.04 GiB | 37.69 GiB |

従来のタイル配置SpeedはQ4重みをCPUで展開する際にGPU向けタイル配置へ直接書き込み、入力も同じ配置に変換します。4MPの20層比較で同じ出力ハッシュのまま3.36%短縮。全生成も228.11秒・物理メモリ2.37 GiBで旧Q4基準PNG・latentに完全一致しました。旧Speed（241.65秒、8.10 GiB）とCompactは別セッションの実測で、全生成の厳密な速度順位は保証しません。BF16との輝度SSIMは0.703（美的品質の評価ではない）。Qualityと8MPは抽出前の過去測定。プロセスのメモリはMac全体の使用量ではなく、DiT容量には他モデルを含みません。

現行Metal版のGUIからQualityも4MP・8ステップで完走し、旧BF16基準PNG・latentに完全一致しました。H3/Anima競合下で655.37秒、物理メモリ2.34 GiB、RSS 4.78 GiB。上の351.04秒は過去の参考値です。8MP Speedの検証はメモリ競合でキャンセルし、完走値は未計測です。

[詳細な測定根拠](docs/benchmarks.md)

高解像度のVAE復元のみ（2304 × 3360、同じlatent・36層・overlap64）ではHalf8のbatch4が98.70秒、batch8が47.02秒（各1回、低負荷時の連続実測）。PNGは完全一致、ピーク物理メモリは0.817→0.920 GiB。CustomとBenchmarksで比較できます。標準プリセットはGPU応答性を考慮してbatch4のままです。[詳細](docs/benchmarks.md)

現行Speedはlatent再拡散にも対応しました。4MPの保存済み画像から2304 × 3360へ拡大し、GUIで1ステップ・50層を完走（480.13秒、物理メモリ3.038 GiB、RSS 3.541 GiB、他の生成処理と競合）。従来Q4行優先版とPNG・latentは完全一致。別の8MP・2層の低負荷比較では行優先2.913秒→タイル2.716秒（6.78%短縮、出力完全一致）。全8ステップの8MP生成時間ではありません。[詳細](docs/benchmarks.md)

最新SpeedはM1 Maxの高解像度Q4でK/VのFP32変換を共有し、値を変えない乗算を省略します。8層の実モデル比較では4MP 4.480→4.308秒、8MP 10.022→9.365秒、全中間出力完全一致。新規4MP・8ステップ全生成は256.29秒、物理メモリ2.35 GiB、RSS 4.95 GiB、従来Q4 PNG・latentと完全一致。前半25.30秒/step、後半30秒台に変動し、過去最良228.11秒に対する全生成の速度改善は未確認です。CustomのAttention Standardで従来経路も選択できます。[根拠](assets/independent-metal-attention-stage.json)。

研究中のFC1/QKVレジスタ先読み方式は、8MPの実データ全7,995行でFC1 462.52→438.31ms、QKV 350.70→335.15ms（各6回の中央値、出力完全一致）。8層の限定適用では4MP 5.358→5.322秒、8MP 16.300→13.333秒、再測定20.009→18.457秒。GPU負荷が変動したため、全生成の高速化は未確定です。Benchmarksに参考比較を追加しましたが、プリセットは変更していません。[根拠](assets/independent-metal-projection-lookahead.json)。

8MP・50層の別プロセス測定では従来69.76秒／物理3.062 GiB／RSS 2.231 GiB、先読み版100.30秒／3.058 GiB／1.991 GiB。出力ハッシュ一致。従来測定終了時にH3が起動し、先読み測定に競合したため、速度の厳密な順位は未確定です。全画像生成時間ではありません。

## 実際の設定比較画面

![Metal版の実測比較GUI](assets/native-gui-benchmarks.png)

解像度別の実測を速度・物理メモリ・RSS・基準画像とのSSIM・DiT重み容量で比較し、その設定を適用できます。数値は計測済みの条件のみ。スクリーンショットは以前のMetal版測定時の画面で、生成作品は含めていません。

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

QualityはBF16、SpeedはQ4融合タイル配置・常駐なし（新規生成・latent再拡散対応）、Compactは物理メモリを抑えたGPU先読みQ4です。SpeedとCompactは同一のQ4出力を確認済み。旧8層常駐方式や0・4・8・16層の比較はCustomとBenchmarksから利用できます。Draft（残差再利用）は出力が変わる実験設定です。任意画像の編集・参照画像エンコードには未対応です。

## ライセンス

コードは[MIT](LICENSE)。参照したコードの表記は[third-party notices](third-party/NOTICE.md)を参照してください。

モデル・変換・生成物は[P-Image-OSSのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE)と[Comfyチェックポイントのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/blob/177745a635feb2f0adf3db3693297cb63fea3dda/LICENSE)に従います。地域・用途の制限を含みます。
