# HypoArgus 安装部署文档
## 一、系统简介
HypoArgus 是一套论证驱动型文档修订多智能体系统。
技术栈：后端 Python3.11 + FastAPI；前端 React+Vite；数据持久化 PostgreSQL。
外部业务系统对接接口规范，查看项目内 `docs/API.md`。

## 二、环境要求
| 组件 | 版本要求 | 说明 |
| ---- | ---- | ---- |
| Python | ≥3.11 | 统一使用 conda 虚拟环境 `HypoArgus` 运行 |
| conda | 任意新版 | 安装、启动、测试全部通过 `conda run -n HypoArgus` 执行 |
| PostgreSQL | 可连通数据库实例 | 系统强依赖，模拟/真实后端都必须配置，用于存储流程状态、会话、运行事件 |
| Node.js + pnpm | Node≥20（推荐v24）、安装pnpm | 仅前端页面编译、启动使用 |
| DashScope API Key | 真实业务后端必填 | 内置4套模型能力：文本解析、假设生成、内容裁决、文稿重写，默认使用 qwen-max |
| 检索服务凭证（可选） | Volcano搜索、毕昇知识库密钥 | 不配置也能正常启动，只是不会自动引用外部资料，修订内容基本和原文一致 |
| Langfuse（可选） | 三组密钥+地址完整配置 | 三项参数全部填完才开启链路追踪，缺任意一项自动关闭，不影响系统运行 |

## 三、完整安装步骤
### 3.1 后端环境与依赖安装（国内网络加速方案1：临时pip国内源）
1. 创建专属 conda 虚拟环境（锁定 Python3.11）
```bash
conda create -n HypoArgus python=3.11 -y
```
2. 项目根目录执行安装，**追加清华pip源参数，解决国内网络下载慢、超时失败**
```bash
conda activate HypoArgus
pip install -e ".[dev]" -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
```
> 项目代码结构说明：源码统一放在 src 目录，代码内可直接导入 domain/agents/infra/api_layer 等模块，内置检索工具包无需额外单独安装。

### 3.2 配置环境变量（密钥文件）
1. 复制模板生成私有配置文件（配置文件已加入忽略清单，禁止上传密钥至代码仓库）
```bash
cp .env.example .env
```
2. 按照模板注释填写参数，核心配置区分必填/可选：
- 必填：`HYPOARGUS_PG_DSN` 数据库连接地址；也可分开填写主机、端口、账号、密码、库名5个变量替代
- 真实业务必填：`DASHSCOPE_API_KEY` 大模型密钥；可选 `DASHSCOPE_MODEL` 自定义模型
- 细分模型配置（可选）：PARSE/HYPOTHESIS/JUDGMENT/REWRITE/SEARCH_AGENT 可单独配置专属密钥、接口地址、模型，未配置则统一复用主DashScope配置
- Langfuse 链路追踪（可选）：`LANGFUSE_SECRET_KEY`、`LANGFUSE_PUBLIC_KEY`、`LANGFUSE_BASE_URL` 三项必须齐全才生效
- 检索服务（可选）：火山搜索、毕昇知识库相关密钥，缺失则自动关闭外部检索能力

3. 如需启用真实检索，额外配置检索子模块环境文件
```bash
cp src/infra/search_agent_vendor/search_agent.env.example src/infra/search_agent_vendor/search_agent/.env
```

### 3.3 数据库初始化
无需手动建表，系统启动时会自动执行幂等建表逻辑（表不存在才创建，重复启动无报错）：
1. LangGraph AI流程断点状态存储表
2. 会话管理、任务锁控制表
3. 运行事件日志展示表
仅需满足两个条件：数据库地址可正常连通、数据库账号拥有建表权限。

### 3.4 前端依赖安装（国内网络优化）
进入web目录，先切换pnpm淘宝镜像，再安装依赖，避免前端包下载超时
```bash
cd web
# 切换国内npm镜像
pnpm config set registry https://registry.npmmirror.com
# 安装前端依赖
pnpm install
```
> 踩坑提示：pnpm 11版本依赖校验容易卡住命令，代码检查、本地调试建议直接调用 `./node_modules/.bin/` 下原生命令，例如 `./node_modules/.bin/vite`

## 四、四种启动方式
### 方式1：一键启动前后端（开发/演示首选）
脚本自动完成环境校验、数据库预检、后端+前端统一启停，支持多种运行模式
```bash
# 默认模式：调用真实大模型，消耗token，页面局域网可访问
scripts/dev-serve.sh
# 模拟模式：不调用大模型、零token消耗，仅验证页面交互与人机流程
scripts/dev-serve.sh --fake
# 本地模式：页面仅本机访问，局域网其他设备无法打开
scripts/dev-serve.sh --local
# 自定义前端端口
scripts/dev-serve.sh --port 5173
```
脚本执行流程：
1. 前置校验 conda、配置文件、端口占用；
2. 读取.env配置，提前检测Postgres连通性，数据库不通直接退出；
3. 启动后端：真实模式监听 127.0.0.1:8000，模拟模式监听 127.0.0.1:8001，后端仅本机可访问；
4. 轮询等待后端就绪，最长等待20秒；
5. 启动前端Vite服务，自动代理接口 `/api`、实时通道 `/ws`，默认内置测试用户 `dev-user`；
6. 打印本机/局域网访问地址，按下 Ctrl+C 可一次性关闭所有前后端进程。

网络约束说明：脚本仅读取内网信息，不会修改防火墙、路由、tailscale配置，无需管理员root权限。

### 方式2：仅启动后端服务（供业务系统对接）
只启动API服务，不启动前端页面，用于第三方系统调用接口
```bash
conda run -n HypoArgus python -m api_layer.server
```
服务内置健康检测、Prometheus监控指标、WebSocket实时推送、后台定时清理任务。
生产环境建议搭配Nginx反向代理，由Nginx传递用户身份请求头；如需修改监听地址、端口，需要自行封装启动入口。

### 方式3：纯命令行批量处理文档（无HTTP页面）
直接读取本地文本文件，输出修订完成的文档，不启动Web服务
```bash
conda run -n HypoArgus python -m runtime.run_real input.txt -o final.md
```

### 方式4：前端生产打包（线上静态资源）
编译前端生产静态文件，产物存放于 `web/dist`，由Nginx托管
```bash
cd web
./node_modules/.bin/tsc --noEmit
./node_modules/.bin/vite build
```
线上部署时，Nginx需将 `/api`、`/ws` 反向代理至后端服务地址。

## 五、部署完成校验
### 5.1 基础接口检测
```bash
# 健康检测，查看数据库、在线会话、WebSocket连接状态
curl http://127.0.0.1:8000/health
# 输出示例：{"db": "ok", "active_sessions": 0, "active_locks": 0, "ws_connections": 0}

# 查看AI流程图，服务就绪才会返回数据
curl http://127.0.0.1:8000/api/agent/graph

# 获取系统监控指标
curl http://127.0.0.1:8000/metrics
```

### 5.2 全链路冒烟测试
发起一次文档修订任务，验证完整流程是否通畅
```bash
curl -X POST http://127.0.0.1:8000/api/agent/run \
  -H 'X-User-Id: u1' -H 'Content-Type: application/json' \
  -d '{"session_id":"smoke-1","document":"这是一段待修订的测试文本。"}'
```
正常返回：任务状态为 `NEED_HUMAN_INPUT`，流程暂停等待人工介入。

## 六、开发自测质量校验（安装完成后执行）
```bash
# 代码规范检查
conda run -n HypoArgus ruff check src tests
# 严格类型校验
conda run -n HypoArgus mypy --strict src
# 离线单元测试（无需大模型密钥，需连通数据库，执行约2分钟）
conda run -n HypoArgus pytest -m "not real_llm" -q
```
说明：真实大模型相关测试用例需要完整DashScope密钥，按需单独执行；工具不会自动格式化、修改已有业务代码。

## 七、运维关键参数
| 配置项 | 数值 | 作用说明 |
| ---- | ---- | ---- |
| 单次任务全局超时 | 1800秒（30分钟） | 单篇文档处理最长时限，超时自动终止任务 |
| 人工介入断点有效期 | 30分钟 | 超时未处理，任务标记为过期 |
| 任务执行锁有效期 | 900秒（15分钟） | 后台定时清理卡死、长期无操作任务 |
| 最大并发会话上限 | 100个 | 超出上限后拒绝新建任务 |
| WebSocket心跳间隔 | 30秒 | 无数据传输时自动发送心跳维持连接 |
| 功能可见控制 | config/visibility.yaml | 修改文件立即生效，无需重启服务 |
