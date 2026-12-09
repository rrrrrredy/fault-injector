# Fault-Injector

## 论文预印本 · Preprint

**Gain, Harm, and Scope in Coding-Agent Patch Review: Real-World Paired Evidence, Budget Interactions, and Pre-Write Gating Limits**

[Zenodo DOI](https://doi.org/10.5281/zenodo.25003384) · [PDF](public_release/paper/main.pdf) · [English guide](public_release/README.md) · [中文导读](public_release/README.zh-CN.md) · [Hugging Face 数据集](https://huggingface.co/datasets/RedinGhost/fi-review-evidence).

评测框架沿用 Apache-2.0。论文、原创图表及公开观测汇编采用 CC BY 4.0。详见[许可说明](LICENSES.md)。

## Stage 3C 单臂 100 步与未见家族配对评估

在 Colab Latest 选择一张 G4、A100 或 H100，点击“全部运行”，在首格确认 Google Drive 授权。首格先建立宿主专用挂载，再拉取冻结代码、安装依赖、启动模型。挂载等待时间为 10 分钟，后续各格复用同一挂载。保持默认的 `START_NEW = False` 即可自动接续当前冻结提交最近创建的运行。如需从 Base 重做一次，将开关设为 True；新开运行后恢复默认值，以便断线时续接。[打开 Stage 3C v2 Notebook](https://colab.research.google.com/github/rrrrrredy/fault-injector/blob/stage3c-sr100-v2/notebooks/fi_stage3c_sr_100.ipynb)

归档位于 `MyDrive/fault_injector_2026/stage3c/<完整 Git SHA>/run-*/`。Base 64 条、Step 50、Step 100 和 Step-100 LoRA 64 条各自上传、读回并核对 SHA-256，随后发布绑定前序里程碑和本次运行的完成记录。检查点含 LoRA、优化器、调度器、Trainer、RNG、数据游标和 SQLite 在线备份。回执记录从挂载端重新打开文件后的 SHA-256；Google DriveFS 的后台同步可能滞后。新虚机只接受能够重新下载且校验通过的工件。每十个不同的正例来源单独归档；最后一批按实际数量提交。虚机回收后重开同一 Notebook、选择原作业卡型并点“全部运行”，已确认的里程碑和导出批次直接读回。例如第 70 步掉线会从第 51 步继续。完成记录在 `commits/`，对应数据包和摘要在 `objects/<SHA-256>/`。

只有归档宿主能访问挂载。训练与评估使用两个低权限系统账号，首格逐一实测其读取私人挂载被拒，训练账号还须无法读取留出切片。候选测试由 WASI 执行。基座与持久化的 Step-100 LoRA 在 addict、docopt 各采 32 条，逐组配对提示、随机种子、采样参数和后端。主指标只计击穿隐藏断言且独立通过 Factory 与 RunCase 的采样。归档读回后打印训练四段轨迹和两家族等权对照。训练规模为四个家族 100 步、400 条采样，整卡每 200 ms 核验 40,960 MiB 预算。

## Stage 3B 单臂 SEARCH/REPLACE 验证

在 Colab Latest 选择 A100、G4 或 H100，点“全部运行”。固定的 4-bit Qwen3-14B 基座新建 LoRA，按 blinker、ordered、termcolor、time 轮转六次，每步 4 条，共 24 步、96 条。允许自然 EOS，生成上限 5,120 tokens，整卡预算为每 200 ms 采样不超过 40,960 MiB。[打开 Stage 3B Notebook](https://colab.research.google.com/github/rrrrrredy/fault-injector/blob/stage3b-sr24-v1/notebooks/fi_stage3b_sr_24.ipynb)

模型从公开提示复制允许的源码路径，在唯一闭合的围栏内提交一组完整的 SEARCH/REPLACE 标记。围栏标签可任意填写或留空。宿主逐行精确匹配一次原文，保留缩进。原文和替换文本相同计为 `noop_edit`，得 −1。应用后的评分仍使用冻结的 WASI 沙盒和 −1、0、+1 奖励。

训练进程退出后，第三格在本地盘恢复 SQLite 快照，将全部 +1 按种子和实际补丁字节去重，每个不同来源都独立通过 Factory 三态验收和三个同源 Case 的 RunCase 语义校验。第四格才挂载 Drive，向 `fault_injector_2026/stage3b/` 写入快照及证据包，读回复算各项计数和平均步时，逐个核对 SQLite 来源与归档 Case。晋级 100 步只签发判断结果。实际启动后续训练需要另行安排。

| 100 步晋级指标 | 24 步最低计数 |
|---|---:|
| 组内奖励有差异 | 19 / 24 组 |
| 含 +1 | 10 / 24 组 |
| 成功应用 | 58 / 96 条 |
| 严格正例 | 22 / 96 条 |
| 独立复核正例覆盖的训练家族 | 2 / 4 个 |

前四项严格超过 3A 正式在线结果和 SR 改标签后的离线密度。四个冻结切片各属一个家族。回执另列去重应用补丁数、去重正例数、正例来源 ID 和 CPU 导出耗时。全部去重来源均有独立证据，且五项全部达线时，`promotion_100` 为真。

## Stage 3A 14B 编辑契约 A/B

在 Colab Latest 选一张 G4、H100 或 A100，打开启动页后点“全部运行”。第一格校验发布标签与源码摘要，准备四个冻结训练切片、WASI 和导出工具，用同一条合成功能回归实测两种编辑格式及 Factory/RunCase 导出。Python 3.13 的工具环境由宿主 pip 安装依赖，支持缺少 ensurepip 的镜像。[打开 Stage 3A Notebook](https://colab.research.google.com/github/rrrrrredy/fault-injector/blob/stage3a-ab-v1/notebooks/fi_stage3a_ab_gate.ipynb)

两臂从相同的 4-bit Qwen3-14B 权重与新建的 LoRA 开始。每臂按 blinker、ordered、termcolor、time 的顺序运行两轮，每组 4 条，共 8 步 32 条。每条最多生成 5,120 tokens，允许 EOS 提前结束。整卡峰值每 200 ms 采样，预算为 40,960 MiB。模型看到健康基线、可编辑路径、公开源码与公开测试。arm_diff 提交标准补丁，arm_sr 提交单个 SEARCH/REPLACE 块，宿主按完整原文行唯一匹配并转出补丁。两臂共用同一个沙盒与 −1、0、+1 奖励。

第四格把快照、回执和已有的正例证据归档到 Google Drive 的 fault_injector_2026/stage3a_ab。Google 可能要求确认本次挂载。读回的 SQLite 会逐臂复算首次失败阶段、成功应用数、语法与导入通过数、严格正例数、组内奖励有差异的组数，以及同步 GPU 后的平均优化器步时。表中的 gate_passed 表示同一臂至少成功应用一条补丁且至少一组出现奖励差异。成功应用、语法与导入通过、严格正例是依次收紧的计数。严格正例另经独立导出复核首例。合成预检样本不进入 A/B 统计。

## Stage 2 GPU 冒烟与 16K 显存标定

打开 [Colab 启动页](https://colab.research.google.com/github/rrrrrredy/fault-injector/blob/stage2b-gpu-v3/notebooks/fi_stage2_gpu_smoke.ipynb)，使用默认最新运行时（Latest）。在“更改运行时类型”中选择 G4 GPU（NVIDIA RTX PRO 6000 Blackwell Server Edition）、H100 或 A100 40GB/80GB，再点“全部运行”。三种卡都使用同一条整卡显存预算。第一格从仓库发布标签自动解析完整提交，核对检出的 SHA 和执行文件树摘要。公开上游的四个训练切片可重建出与私有 HF 发布逐字节相同的 actor 和 grader 归档，两个 SHA-256 都通过才继续，模型只接收 actor。

准备步骤检查实际分配的型号、可用显存与原生 CUDA PyTorch 的硬件 bf16 能力，并在独立环境中保护镜像的 PyTorch 和 CUDA 组件。已适配的 vLLM 轮子与原生 ABI 匹配时复用模型权重，其他受支持的环境由 TRL 使用 Transformers 生成。每次 GPU 回执记录实际后端及 Torch、CUDA 版本。云端实际完成的作业给出该型号的实测结果。

第二格运行 4B 的 30 个优化器步，首个有效候选经 Factory 和 RunCase 独立复核。若没有有效候选，回执记录 `no_verified_candidate`。第三格在独立进程中保留完整公开源码，将输入补到 11,264 tokens。单步四条输出各达到 5,120 tokens 才通过 16K 标定。两个作业都从加载模型前开始，每 200 ms 用 `nvidia-smi` 采样整卡显存。任一采样超过 **40,960 MiB** 即终止作业并记录超预算。回执含 `gpu_name`、`gpu_total_mib`、`whole_gpu_peak_mib`、`within_40gb_budget` 及 PyTorch 分配和保留峰值。第四格在两个作业均通过并退出后挂载 Drive，上传快照及回执归档，再从 Drive 读回至全新本地目录验证断点。首次挂载可能需要 Google 授权。

Windows 或 Ubuntu 从仓库根目录执行 `python -m stage2.colab_grpo --mode mock-preflight`。裸克隆用一个合成种子做真实 Git 工作树、奖励和 SQLite 快照恢复检查。设置 `FI_WORK_DIR` 后，同一命令读取其 `train/` 下两个冻结数据包及 `wasi/` 中准备好的解释器，并实际启动隔离探针。

## 阶段 2 的 CPU 接口

在仓库根目录可直接导入以下模块。训练数据锁定到 Hugging Face 提交 `29b9338d1742ec1013bbc72e533eba3c0be8c274` 的 `train/actor.zip` 和 `train/grader.zip`。两份归档逐字节校验后，沙盒只接受 `blinker`、`ordered`、`termcolor`、`time` 四个种子 ID。评分端保管 grader 和完整验收回执，模型输入使用 actor。

```python
from stage2.sandbox import Pool
from stage2.rewards import evaluate, export_case, extract_diff, reward
from stage2.state_store import open_state, record_step, snapshot, restore, cursor_state

with Pool(train_dir, runtime=wasi_dir) as pool:
    observation = evaluate(pool, seed_id, completion)
    # observation["reward"] is the scalar. Raw diffs can also be passed to pool.verify().
with open_state(db_path) as con:
    record_step(con, run_id, step, [
        {"seed": seed_id, "completion": completion, "result": observation}
    ], metadata={"next_seed": next_seed_id})
    archive = snapshot(con, archive_path)
db, checkpoint = restore(archive, new_empty_directory)
```

`Pool(train, *, runtime, workers=WORKERS, timeout=12, drive_paths=(), exempt_drive_paths=())` 支持并发调用 `verify(seed_id, diff, *, timeout=None)`。默认并发数为 `min(4, max(1, (os.cpu_count() or 2) // 2))`。宿主 Git 只操作冻结切片中的现有 Python 源文件。候选代码在无网络的 WASI CPython 内执行，源文件、测试及解释器目录只读。`drive_paths` 用来补充自定义挂载点。可读的 Drive 挂载会阻止启动。只有显式列入 `exempt_drive_paths` 的路径可豁免宿主侧检查，来宾的只读目录范围始终固定。退出上下文会等候在途验证结束并清理工作树。

`extract_diff(completion)` 提取补丁。`evaluate(pool, seed_id, completion, *, timeout=None)` 运行验证，`reward(observation)` 是可单独调用的纯函数。冻结断言在故障态失败、反向补丁还原全绿且指纹一致得 `+1`，补丁应用后原测试仍全绿得 `0`，无效补丁、超时或其他验证失败得 `-1`。结果包含 `reason`、`files_changed`、`syntax_ok`、`import_ok`、`failed_nodes`、两态退出码和重置指纹。

`export_case(train, seed_id, completion, *, runtime, tools, out)` 独立复验正例，生成三个同源 Case，并返回带有两次重置指纹和 RunCase 语义校验结果的回执。`out` 须为空，输出包含 `cases/`、`candidate.diff`、`fixture.bundle` 和 `receipt.json`。三个解释器哈希种子为 `1729`、`2027`、`4093`。`source_count` 按候选补丁来源计数。

`record_step(con, run, step, rollouts, *, metadata=None)` 在同一事务中提交一个 step 的全部评估记录和断点元数据。`cursor_state(con)` 返回各 run 的末次 step、元数据及总记录数。`snapshot(con, archive)` 用 SQLite 在线备份生成 ZIP 和同名 `.sha256`。`restore(archive, new_directory)` 校验归档、数据库摘要和 SQLite 完整性，返回 `(数据库路径, 断点摘要)`。活跃数据库始终放在本地磁盘。

### 从干净环境复算

使用 CPython 3.12、Git 和带 npm 的 Node.js，在已激活的空 Python 虚拟环境中执行。前四条命令准备受信依赖和冻结输入。最后一条在本地离线运行，生成 `cpu-receipt.json`。已有上述两份 HF 归档时，`--train` 可直接指向存放它们的目录，跳过 `prepare-train`。Ubuntu CI 在独立网络命名空间中执行相同验收。

```shell
python -m pip install -r stage2/requirements-cpu.txt
python -m stage2.sandbox prepare --runtime evidence/setup/wasi
python -m stage2.check prepare-train --train evidence/setup/train
python -m stage2.rewards prepare-export --tools evidence/setup/export
python -m stage2.check verify --train evidence/setup/train --runtime evidence/setup/wasi --tools evidence/setup/export --out evidence/stage2-check
```


## 阶段 1 数据集重放

在冻结提交上运行 `python stage1/build.py`。需要 CPython 3.12、Git 和带 npm 的 Node.js。命令从指定 Git 对象重建切片，使用固定版本的 Qwen3-14B 分词器，分别运行公开与隐藏测试，并用阶段 0 的 Factory 与 RunCase 验收两道真实回归。输出位于本次独立的 `evidence/stage1-*/` 目录。也可以用 `--output <空目录>` 指定位置。

训练、未见种子和历史回归按仓库家族两两隔离。输入清单见 [manifest.json](stage1/manifest.json)，复算目标见 [fingerprints.json](stage1/fingerprints.json)。完整审计记录在 `audit.json`，两套可分发包在 `release/`。只向训练端提供 train 的 actor 数据；评测时只向参与者提供单题 actor 目录。评分端持有 grader 归档与出处，三份同源 Case 计一个真实回归。数据集卡片分别说明署名、原始许可与适用范围。

## 阶段 0 的历史参照题

这个仓库的阶段 0 重放一个真实 Python 回归。humanize 4.11.0 把 `naturalsize(1.123456789)` 显示为 `1 Bytes`，4.12.0 保留了小数。这里使用上游 4.12.0 的提交和其直接后继修复，调用 Workflow Environment Factory 物化 Case，再交给 RunCase CLI 做语义校验。[原工单](https://github.com/python-humanize/humanize/issues/239) · [合入的修复 PR](https://github.com/python-humanize/humanize/pull/240)

## 重放

需要 Git、可创建 venv 的 CPython 3.12 以及自带 npm 的 Node.js。CI 固定使用 Python 3.12.14 和 Node.js 24.22.3。首次准备从 GitHub、PyPI 和 npm 取得固定输入，执行目标断言时只读取本地文件。

```shell
git clone https://github.com/rrrrrredy/fault-injector.git
cd fault-injector
python replay.py
```

在新建的临时目录中，入口按提交拉取源码，用上游 Python 约束安装 Pydantic、JSON Schema 校验器和 pytest，按上游 npm 锁构建并链接真正的 `rci`。四个提交、三个 Schema 内容摘要、真实回归出处和经确认的变量值均在 [stage0.lock.json](stage0.lock.json)。本阶段执行两个上游，另外两个只登记版本。

## 核对证据

每次执行向终端打印证据目录。成功时，其中有 `receipt.json` 和 `cases/case-{0,1,2}.json`。Ubuntu 工作流也会上传这四份文件。[GitHub Actions](https://github.com/rrrrrredy/fault-injector/actions/workflows/replay.yml)

- 基础 Case 调用与工单相同的断言，预期输出是 `1 Bytes`。其 nodeid 为 `fixtures/test_humanize_239.py::test_fractional_bytes`。夹具从当前工作树加载公开 API `humanize.naturalsize` 所导出的函数实现，避免源代码检出缺少构建时生成的版本文件。两次执行共用同一份夹具。
- 基础和派生 Case 的默认精度依次为 `%.1f`、`%.0f`、`%.3f`。输入 3000 字节时三个格式产生可区分的输出。原工单的小数点问题在三个配置中共享一个来源 ID。派生 Case 另含 Factory 生成的 `parent_case_id`。
- `cases[0].faulty` 和 `cases[0].fixed` 保留 Factory 实际子进程的输出、退出码和耗时。`reset_fingerprint_1` 和 `reset_fingerprint_2` 记录上游在两次独立物化时实际返回的指纹，可与 `validation.baseline_manifest_ref` 比对。Factory 指纹包含文件的可执行权限位，因此在每个宿主内比较三值；两个操作系统间可另核对 Git 原始 `baseline_git_tree`。
- `rci validate --semantic cases` 在证据目录对三份导出文档一次完成校验。只有三个 Case 都通过 Factory 验收、同源计数等于一且 CLI 返回 0，入口才写出最终回执。

这是受信夹具的宿主重放。Blueprint 保留固定镜像摘要，实际执行器在回执中记录为 `local-test-only`；重放使用主机 Python。两处观察代码原样返回 Factory 的指纹和进程结果，让文件保存上游默认结果对象没有保留的证据。[镜像摘要记录](https://github.com/docker-library/repo-info/blob/abe9d0133c7e10ada4cb0eff33aad5d1019bfd1e/repos/python/remote/3.12-slim.md)

## 许可

项目与随附的 RunCase Schema 使用 Apache-2.0，署名见 [NOTICE](NOTICE)。重放按固定提交获取的 humanize 使用上游 MIT 许可证。[项目许可](LICENSE) · [humanize 许可](https://github.com/python-humanize/humanize/blob/a0602c70bb6e11322107b51114333bab7adab021/LICENCE)
