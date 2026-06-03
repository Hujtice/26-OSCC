# OSCC / ns-3.31 环境配置指导（第三种方式）

本方式使用 GitHub 上预编译的 WebRTC 头文件与 `libwebrtc.a`，**无需自行编译 WebRTC**，适合快速搭建仿真环境。

---

## 一、下载 WebRTC 头文件与库

从以下仓库下载预编译的 webrtc 头文件和 `libwebrtc.a`：

- **https://github.com/SoonyangZhang/webrtc-header-lib**

解压/克隆后，目录结构需满足 ex-webrtc 的约定（见下方 `WEBRTC_SRC_DIR` 说明）。

---

## 二、配置环境变量

ex-webrtc 的 `wscript` 中约定：

```python
webrtc_code_path = os.environ['WEBRTC_SRC_DIR']
webrtc_lib_path = os.path.join(webrtc_code_path, 'out', 'm84', 'obj')
webrtc_absl_path = os.path.join(webrtc_code_path, 'third_party', 'abseil-cpp')
```

因此 **`WEBRTC_SRC_DIR` 必须指向「webrtc 的 src 目录」**，即该目录下需存在：

- `out/m84/obj/libwebrtc.a`
- `third_party/abseil-cpp`（头文件）

### 方式 A：写入系统 profile（所有用户、长期有效）

```bash
sudo gedit /etc/profile
```

在文件末尾添加（请将路径改为你实际放置 webrtc-header-lib 的路径）：

```bash
export WEBRTC_SRC_DIR=/你的路径/webrtc-header-lib/src
```

保存后使配置生效：

```bash
source /etc/profile
```

### 方式 B：仅当前终端有效

```bash
export WEBRTC_SRC_DIR=/你的路径/webrtc-header-lib/src
```

例如本项目若将 webrtc-header-lib 放在 OSCC 下：

```bash
export WEBRTC_SRC_DIR=/home/hjt/OSCC/webrtc-header-lib/src
```

---

## 三、修改 ns-3 告警选项（减少编译噪音）

需要修改的文件是 **`ns-allinone-3.31/ns-3.31/waf-tools/cflags.py`**（不是 cflags.h）。

将 **GccTraits** 类中的 `warnings_flags` 改为：

```python
self.warnings_flags = [['-Wall'], ['-Wno-unused-parameter'], ['-Wextra']]
```

原始内容一般为（含 `-Werror`，编译更严格）：

```python
# self.warnings_flags = [['-Wall'], ['-Werror'], ['-Wextra']]
```

**说明**：本仓库中已按上述方式修改，若你从干净 ns-3.31 开始，请自行改这一处。

---

## 四、确认 ex-webrtc 位置

将 **ex-webrtc** 目录放在：

```
ns-allinone-3.31/ns-3.31/src/ex-webrtc
```

本项目中已存在该目录，无需再移动。

---

## 五、使用 clang++ 编译 ns-3

在 **ns-3.31** 目录下执行：

```bash
cd /home/hjt/OSCC/ns-allinone-3.31/ns-3.31

# 若已写入 /etc/profile，先加载
source /etc/profile

# 使用 clang++ 与 C++14
export CXX="clang++"
export CXXFLAGS="-std=c++14"

./waf configure
./waf build
```

---

## 六、运行示例（webrtc-static）

1. 将 **webrtc-static.cc** 放在 `ns-allinone-3.31/ns-3.31/scratch/` 下。  
   （本项目中 `scratch/webrtc-static.cc` 已存在。）

2. 重新配置并编译：

```bash
cd /home/hjt/OSCC/ns-allinone-3.31/ns-3.31
source /etc/profile
export CXX="clang++"
./waf configure
./waf build
```

3. 运行：

```bash
./waf --run webrtc-static
```

---

## 七、常见问题

| 问题 | 处理 |
|------|------|
| `WEBRTC_SRC_DIR` 未设置 | 每次打开终端执行 `source /etc/profile`，或在当前终端 `export WEBRTC_SRC_DIR=...`。 |
| 找不到 `libwebrtc.a` | 确认 `$WEBRTC_SRC_DIR/out/m84/obj/libwebrtc.a` 存在；若使用 webrtc-header-lib，请按该仓库说明放置目录。 |
| 使用现有 webrtc 源码目录 | 若你已有完整 webrtc 源码，则 `WEBRTC_SRC_DIR` 应指向该 webrtc 的 **src** 目录（例如 `.../webrtc/src`）。 |

---

## 八、与本项目路径对照

- 项目根目录：`/home/hjt/OSCC/`
- ns-3.31 目录：`/home/hjt/OSCC/ns-allinone-3.31/ns-3.31`
- 若采用 **webrtc-header-lib** 且放在 OSCC 下，可设为：  
  `export WEBRTC_SRC_DIR=/home/hjt/OSCC/webrtc-header-lib/src`  
  具体以 webrtc-header-lib 仓库的目录结构为准（需含 `out/m84/obj` 与 `third_party/abseil-cpp`）。
