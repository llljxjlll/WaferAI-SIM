# 恢复与原件索引

以下证据路径均相对于受管归档 `archives/P0-ARCHIVE-001/rev1/`。有权限的复核者从归档的 `HANDOFF.md` 获取原件定位、依赖核对与历史缺口说明。归档内的 `SHA256SUMS` 校验实际文件，`SOURCE-MAP.json` 记录各副本出处。

## 恢复源码

先在归档根运行 `sha256sum -c SHA256SUMS`。在单独的新目录从 `baseline-65b0d7fe.bundle` 恢复。下例要求事先设定 `archive` 为归档根，`restore` 为新建的私有恢复目录。

```sh
umask 077
git init --bare "$restore/source.git"
git -C "$restore/source.git" bundle verify "$archive/baseline-65b0d7fe.bundle"
git -C "$restore/source.git" fetch --no-tags "$archive/baseline-65b0d7fe.bundle" refs/archive/baseline:refs/archive/baseline
git -C "$restore/source.git" fsck --full --strict
git -C "$restore/source.git" rev-parse refs/archive/baseline refs/archive/baseline^{tree}
test ! -e "$restore/source.git/objects/info/alternates"
```

恢复前清除注入共享对象库的 Git 环境变量，例如 `GIT_OBJECT_DIRECTORY`、`GIT_ALTERNATE_OBJECT_DIRECTORIES` 和 `GIT_COMMON_DIR`。用 [首页](README.md) 的完整提交与 tree 核对输出。需要检查工作文件时，可从已核定的本地恢复库导出指定 tree。构建、运行或部署需按当时的受管批准另行执行。

## 历史构建与冒烟

两次历史构建在各自干净的行为提交工作树从受管根调用 `tools/build.sh dev --jobs 2`。独立构建另有 `--timeout 3939` 及锁、configure 和外层超时约束。两套 dev 构建使用 Ninja、ccache 和 RelWithDebInfo，configure、build、外层命令均退出 0。GCC/G++ 16.2.0，CMake/CTest 4.5.1，Ninja 1.13.0 系列，ccache 4.12.3，Python 3.11.18，SystemC 2.3.3 QuickThreads，SQLite 3.40.1。Sanitizer 与 SystemC pthread coroutine 均关闭。绝对路径参数、实际 cwd、版本和工具摘要见原始 manifest 与各构建的 `build-metadata/`。归档中的 ELF 保存历史字节身份，完整宿主机环境的可移植复建与执行尚未验证。

| 已执行的受管入口（各自源码根 cwd） | 开发原件目录 | 独立原件目录 | 结果 |
| --- | --- | --- | --- |
| `tools/build.sh dev --jobs 2` | `evidence/base/dev-build/` | `evidence/base/independent-build/` | 两套原构建成功 |
| `tools/test.sh dev isa_v1_selftest` | `evidence/base/dev-isa/` | `evidence/base/independent-isa/` | 两个精确 CTest 自测均 0；CTest 在构建根启动 `npusim --isa-v1-selftest` |
| `tools/test.sh dev program_p5_endpoint_runtime_base` | `evidence/base/dev-p5/` | `evidence/base/independent-p5/` | 两个精确 CTest 均 0；Python runner 从 `build-wafer-dev/program-runtime-ctest` 启动，使用 fixture、P5 Oracle、NUMA 和大包硬件、仿真与映射配置 |

P5 Base 的 Trace、探针配置和审计在 `evidence/base/developer-binding/` 与 `evidence/base/reviewer-binding/`。128 B、4 KiB、32 KiB 情形保护字节实际分别为 3968、0、4096。4 KiB 以偏移 0 占满 4096 B 检查区域，载荷仍经校验，保护字节循环为空。该情形的保护区留证仍待补齐。

## 三条主线的原件定位

| 证据 | 归档相对路径 |
| --- | --- |
| 冻结的原核验回执、批准快照 | `private-mail/original-verification-mail.json`、`approval/` |
| 行为源码恢复回执 | `receipts/coordinator-developer-restore-check.log` |
| B05 开发与独立真实运行、runner 自测 | `evidence/b05/dev-runtime/`、`evidence/b05/independent-runtime/`、`evidence/b05/dev-selftest/`、`evidence/b05/independent-selftest/` |
| B07 原门槛运行、四次仿真输出、启动器副本与复判 | `evidence/b07/strict/`、`evidence/b07/capture/`、`evidence/b07/binding/`、`evidence/arch-independent-binding/` |
| B09 开发两次、独立 TP1、独立诊断及 TP2 边界 | `evidence/b09/dev-first/`、`evidence/b09/dev-repeat/`、`evidence/b09/independent-runtime/`、`evidence/b09/diagnostic/`、`evidence/b09/tp2/` |
| 三线所用构建 | `evidence/builds/repro-dev/`、`evidence/builds/arch-independent/`、`evidence/builds/arch-dev/` |
| A/B 核定节选与业主基准清单节选 | `private-mail/experiment-definitions-mail.json`、`private-mail/owner-context-mail.json` |

正式 CTest 的 `manifest.json` 记录实际 bwrap/CTest argv 和 cwd，`tests-LastTest.log` 记录 runner 命令和 cwd，JUnit 和 `verdict.json` 记录实际结果。B07 的受管命令见 `manifest.json`，场景输入、配置与子进程输出见同组归档。未来复验应恢复相同提交和输入、核对构建身份，并经受管锁和原判据执行。原件中逐次临时文件的缺口见[三条主线](benchmarks.md)。
