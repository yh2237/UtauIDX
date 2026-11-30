# UtauIDX

UTAU音源向けにチューニングされたkNN-VCみたいな物のGoライブラリです。UTAU音源の索引作成と参照音声の声質変換を行えます。

## 特徴

- スペクトル包絡と非周期性は対象のUTAU音源の録音のみから取得します。
- 音源ごとの学習は行わず、固定の事前学習エンコーダで特徴量とWORLDパラメータを抽出して `.utsp` 索引を作成します。
- WORLDエンジン（`index.World`）と任意のOto-Babbleレンダラ（`speechpool.PhraseRenderer`）をインターフェースで注入するため、特定のリサンプラや [UtauTTS](https://github.com/yh2237/UtauTTS) に依存しません。
- `index.EstimateC35` による事前判定で正弦波系音源の二重ビルドと不要な逆再生プールを省き、`index.BuildContext` の2段階パイプライン（WORLD 解析 → 特徴量符号化）と `PartCache` で再構築コストを抑えています。

## パッケージ構成

- `service`: 索引のライフサイクル管理、非同期ビルドキュー（`JobManager`）、キャッシュ整理（`Cleanup`）、一覧取得（`ListIndexes`）、参照音声変換（`Convert` / `ConvertWithIndex`）
- `encoder`: 音声特徴量エンコーダ（`WavLM`・`Wav2Vec2-Espeak`・`Whisper`、および外部推論ストア）
- `speechpool`: `oto.ini` 走査、言語非依存の疑似発話（Oto-Babble）生成、`PhraseRenderer`、発話プール管理
- `index`: マルチチャンネル索引形式 `UTSP v1`、`EstimateC35`、`BuildContext`、分離部分キャッシュ（`PartCache`）
- `matcher`: `gap` / `xling` 自動制御とマルチチャンネル類似度照合
- `vocoder`: `WorldVocoder` による音響パラメータ復号と WORLD 再合成
- `audio`: PCM / WAV の入出力とトリミング
- `atomicfile`: 原子的ファイル保存

## 利用例

```go
package main

import (
	"context"
	"log"

	"github.com/yh2237/UtauIDX/encoder"
	"github.com/yh2237/UtauIDX/index"
	idxservice "github.com/yh2237/UtauIDX/service"
)

func convert(ctx context.Context, world index.World, reg *encoder.Registry, refAudio []float64, refRate int) ([]float64, int) {
	svc, err := idxservice.New(idxservice.Config{
		CacheDir: "./cache/utauidx",
		World:    world,
		Encoders: reg,
	})
	if err != nil {
		log.Fatal(err)
	}
	defer svc.Close()

	res, err := svc.Convert(ctx, idxservice.ConvertRequest{
		Index:      idxservice.IndexSpec{BankRoot: "./voice/my-utau-bank"},
		Audio:      refAudio,
		SampleRate: refRate,
	})
	if err != nil {
		log.Fatal(err)
	}
	return res.Audio, res.SampleRate
}
```

## 索引ファイル形式

拡張子 `.utsp`（`UTSP v1`）に、量子化された特徴量チャンネル、5ms WORLDパラメータ（60 次スペクトル包絡・帯域別非周期性・F0）、およびヘッダメタデータ（`Source`, `CacheKey`, `Color`, `Tone`, `PoolMode`, `Reversed`, `C35`, `Frames`, `Files`, `CreatedAtUnix`, `BuildDurationMS`）を格納します。`service.ListIndexes(dir)` はヘッダのみを読み取り、バージョン不整合の古い索引には `Stale: true` を付与します。

## ライセンス

MIT License（[LICENSE](LICENSE)）。
