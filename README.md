# NV1 CUDA Player

**Probably the most GPU-hungry MIDI player in the world.**<br>
**たぶん世界一 GPU を食う MIDI プレーヤー。**

### ⬇ [Download / ダウンロード (Windows x64, v0.1.0)](https://github.com/ryugyosoft-max/nv1-cuda-player/releases/download/v0.1.0/NV1Player-v0.1.0-win-x64.zip)

Unzip it and run `NV1Player.exe` — no installer, no CUDA Toolkit needed. Other versions: [Releases](https://github.com/ryugyosoft-max/nv1-cuda-player/releases/latest)<br>
zip を展開して `NV1Player.exe` を起動するだけ。インストールも CUDA Toolkit も不要です。ほかのバージョン：[Releases](https://github.com/ryugyosoft-max/nv1-cuda-player/releases/latest)

![NV1 CUDA Player playing a 10 KB MIDI file on an RTX GPU](docs/images/hero.png)

> 10 KB の MIDI を鳴らすのに GPU を使う、世界一アホな MIDI プレーヤーです。

## Full circle / 一周して元の場所へ

![The STG2000 (NV1) Audio Engine in 1995 next to this player's CUDA kernel in 2026](docs/images/then-and-now.svg)

The NV1 was more than a graphics chip. The STG2000 put an **Audio Engine** on the same internal 600 MB/s "NV BUS" as
the graphics and video engine: one chip for 2D/3D, video, wavetable sound and even Sega Saturn game pads. It tried to
do everything at once, and NVIDIA's next chip, the RIVA 128, dropped the sound and did graphics only. Every NVIDIA GPU
since has descended from that decision.

This player puts the sound back on the graphics chip. Thirty years on, even the memory has swapped places. The 6 MB
Large bank was bigger than the board's 1–4 MB of DRAM, so the wavetable had to stay in host memory and reach the chip
over PCI. Now the whole bank sits in VRAM, and the CPU only keeps the books.

NV1 は単なるグラフィックチップではありませんでした。STG2000 は、グラフィック／ビデオエンジンと同じ内部バス
「NV BUS」（600 MB/s）に **Audio Engine** を載せていました。2D/3D、ビデオ、Wavetable の音、さらにセガサターンの
パッドまで、1 つのチップで全部こなそうとしたのです。欲張りすぎたこの設計は続かず、次の RIVA 128 では音を外して
グラフィック専用になりました。それ以降の NVIDIA の GPU は、すべてこの決断の上にあります。

このプレーヤーは、その音をもう一度グラフィックチップに戻したものです。30 年たって、置き場所まで入れ替わりました。
当時は 6 MB の Large バンクがボードの 1〜4 MB の DRAM に入りきらず、Wavetable はホストのメモリに置いて
PCI 経由でチップに送るしかありませんでした。今はバンクがまるごと VRAM に載り、CPU は帳簿付けをするだけです。

## Useless spec sheet / 無駄スペック表

| | |
|---|---|
| Size of the song<br>曲のサイズ | 10 KB |
| CUDA kernel launches while playing it<br>再生中の CUDA カーネル起動回数 | 93.75 per second — 5,625 per minute, ~8,000 per song<br>毎秒 93.75 回・毎分 5,625 回・1 曲で約 8,000 回 |
| GPU threads per launch<br>1 回あたりの GPU スレッド数 | voices × 512 (one thread per voice per sample)<br>ボイス数 × 512（1 ボイス × 1 サンプル = 1 スレッド） |
| What the original hardware had<br>元のハードウェア | a 350-MIPS audio engine (1995)<br>350 MIPS の音源回路（1995 年） |
| What this runs on<br>これが動いているもの | a whole CUDA GPU (measured on an RTX 5060)<br>CUDA GPU まるごと（RTX 5060 で計測） |
| VRAM reserved for the sound bank<br>音色バンク用に確保する VRAM | 8 MB, for a 6 MB bank<br>6 MB のバンクのために 8 MB |
| GPU time spent synthesizing<br>音の合成に使う GPU | ~1 % |
| GPU time spent making the UI glow<br>UI を光らせるのに使う GPU | ~16 % — the eye candy costs 17× more than the music<br>約 16 %。見た目のほうが音より 17 倍 GPU を食う |
| Latency<br>遅延 | 53 ms, which is perfectly fine for a 1995 sound chip<br>53 ms。1995 年のサウンドチップなら全然アリ |

## What is this / これは何

A real-time MIDI player that loads the wavetable of the **NVIDIA NV1** (1995; Diamond Edge 3D, also sold as the
SGS-Thomson STG2000) into VRAM and synthesizes every voice with **CUDA**, ~10 ms at a time, the way the NV1's 350-MIPS
audio engine mixed its 32 hardware channels. It can also play the **Microsoft GS Wavetable Synth** sound set that
still ships with Windows (`gm.dls`).

1995 年の **NVIDIA NV1**（Diamond Edge 3D。SGS-Thomson STG2000 としても販売）の Wavetable を VRAM に載せ、
NV1 の 350 MIPS の音源回路が 32 チャンネルを合成していたのと同じように、約 10 ms ごとに全ボイスを **CUDA** で
リアルタイム合成する MIDI プレーヤーです。今の Windows にも入っている **Microsoft GS Wavetable Synth** の
音色（`gm.dls`）も鳴らせます。

**The NV1 sound banks are not included** — bring your own (see [Sound banks](#sound-banks-not-included--音色バンク同梱していません)).<br>
**NV1 の音色バンクは同梱していません。** お持ちのドライバから用意してください（[音色バンク](#sound-banks-not-included--音色バンク同梱していません)を参照）。

## Requirements / 動作環境

- Windows 10 / 11 x64
- An NVIDIA GPU with a current driver (Turing / GTX 16xx or newer; the kernel is shipped as PTX for `compute_75`)<br>
  NVIDIA の GPU と最新のドライバ（Turing 世代 / GTX 16xx 以降。カーネルは `compute_75` 向け PTX で同梱）
- Microsoft Edge WebView2 Runtime (already present on Windows 11)<br>
  Microsoft Edge WebView2 ランタイム（Windows 11 には最初から入っています）

## Sound banks (not included) / 音色バンク（同梱していません）

The NV1 wavetable banks are part of NVIDIA's NV1 driver package and **cannot be redistributed**, so they are not in
this repository or in releases. If you have the driver, copy the bank files into a folder named `nv1-banks` next to
`NV1Player.exe` (or point the `NV1_BANKS` environment variable at a folder).

NV1 の音色バンクは NVIDIA の NV1 ドライバの一部で、**再配布できない**ため、このリポジトリにも Release にも
入っていません。ドライバをお持ちの方は、バンクファイルを `NV1Player.exe` の横の `nv1-banks` フォルダに
置いてください（環境変数 `NV1_BANKS` でフォルダを指定することもできます）。

| File / ファイル | Bank / バンク |
|------|------|
| `NVMIDILG.BNK` | NV1 Large — 16-bit, 6 MB |
| `NVMIDISM.BNK` | NV1 Small — 8-bit, 1 MB (driver v2.21) |
| `NVMIDISM-v2.0.BNK` | NV1 Small from driver v2.0 (optional; rename it to this)<br>ドライバ v2.0 の Small（任意。この名前に変えて置く） |

Missing banks are shown greyed out. `gm.dls` is used straight from Windows. A short original demo tune
("Silicon Dawn", CC0) is built into the player, so it works even before you add any bank.

無いバンクはグレーアウトされます。`gm.dls` は Windows のものをそのまま使います。オリジナルのデモ曲
「Silicon Dawn」（CC0）を内蔵しているので、バンクを置く前からすぐ鳴らせます。

## Usage / 使い方

```
NV1Player.exe [song.mid]          open the player (or drop a .mid / .rmi onto the window or the exe)
                                  プレーヤーを開く（.mid / .rmi をウィンドウや exe にドロップしても OK）
```

Space = play / pause, ← / → = seek 5 s. Click a channel row to edit that part.
Part knobs follow the master knob (or the file's CC7 / CC91) until you turn them; double-click returns to AUTO.

Space で再生／一時停止、← / → で 5 秒シーク。チャンネルの行をクリックすると、そのパートを編集できます。
パートのつまみは、回すまでは全体のつまみ（または MIDI ファイルの CC7 / CC91）に従い、
回すとそのパートだけ上書きします。ダブルクリックで AUTO（全体に従う状態）に戻ります。

Command-line rendering (no sound card needed) / コマンドラインで WAV に書き出し（サウンドカード不要）:

```
NV1Player.exe --rt-render BANK song.mid out.wav [--sr 44100] [--params "{\"reverb\":64}"]   real-time engine / リアルタイム音源
NV1Player.exe --render    BANK song.mid out.wav [--reverb N] [--voices 32]                  whole-song GPU render / 曲全体を一括描画
```

## Building / ビルド方法

- Rust (stable, MSVC toolchain) and Visual Studio Build Tools (C++)<br>
  Rust（stable、MSVC ツールチェーン）と Visual Studio Build Tools（C++）
- CUDA Toolkit (for `nvcc`; `build.rs` compiles `src/nv1_voices.cu` to PTX). At run time only the NVIDIA driver
  (`nvcuda.dll`) is needed.<br>
  CUDA Toolkit（`nvcc` 用。`build.rs` が `src/nv1_voices.cu` を PTX にコンパイルします）。
  実行時に必要なのは NVIDIA ドライバ（`nvcuda.dll`）だけです。

```
cargo build --release
```

The UI (`ui/index.html`) and the demo tune (`assets/demo.mid`, generated by `tools/make_demo.py`) are embedded
into the executable.

UI（`ui/index.html`）とデモ曲（`assets/demo.mid`。`tools/make_demo.py` で生成）は exe に埋め込まれます。

## How it works / 仕組み

```
 MIDI file ──► sequencer ──► voice state (pos, envelope, release, LFO)  ── per 10.7 ms block ──►
   CUDA kernel nv1_rt: thread = voice × frame, wavetable int16 in VRAM, linear interpolation,
   ADSR / vibrato / tremolo, atomicAdd into dry / reverb / chorus buses
   ──► CPU: partitioned-convolution reverb, chorus, crunch, limiter ──► WASAPI
```

The UI is a WebView2 window talking to the engine over a local HTTP API (127.0.0.1 only).
`tools/python/` holds the original Python prototypes (bank loaders, CPU reference renderer, CuPy engine);
the Rust engine matches the offline renderer to ±1 LSB.

MIDI ファイル → シーケンサ → ボイスの状態（再生位置・エンベロープ・リリース・LFO）→ 10.7 ms のブロックごとに
CUDA カーネル `nv1_rt`（1 スレッド = 1 ボイス × 1 サンプル。VRAM 上の int16 Wavetable を線形補間し、ADSR・ビブラート・
トレモロをかけて、ドライ／リバーブ／コーラスの各系統に atomicAdd で足し込む）→ CPU でリバーブ・コーラス・Crunch・
リミッター → WASAPI、という流れです。

UI は WebView2 のウィンドウで、ローカルの HTTP API（127.0.0.1 のみ）で音源とやり取りします。
`tools/python/` には最初に作った Python 版（バンクの読み込み、CPU 版の基準レンダラー、CuPy 版エンジン）が入っています。
Rust 版の音は、この基準レンダラーと ±1 LSB まで一致することを確認しています。

## Disclaimer / 免責事項

This is an independent hobby project. It is not affiliated with, endorsed by or supported by NVIDIA, Diamond
Multimedia or Microsoft. NVIDIA and NV1 are trademarks of NVIDIA Corporation; other names are trademarks of their
respective owners. No NVIDIA or Microsoft files are included.

これは個人の趣味のプロジェクトです。NVIDIA、Diamond Multimedia、Microsoft とは関係がなく、承認やサポートも
受けていません。NVIDIA と NV1 は NVIDIA Corporation の商標で、その他の名称は各社の商標です。
NVIDIA と Microsoft のファイルは一切含まれていません。

## License / ライセンス

MIT — see [LICENSE](LICENSE). The demo tune `assets/demo.mid` is CC0.

MIT ライセンスです（[LICENSE](LICENSE) を参照）。デモ曲 `assets/demo.mid` は CC0（著作権放棄）です。
