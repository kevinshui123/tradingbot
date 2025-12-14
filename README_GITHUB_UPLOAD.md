# 一键上传到 GitHub

## 最简单的方法

只需要运行一个脚本，按提示输入信息即可！

### 步骤 1：运行脚本

双击运行 `upload_to_github_auto.ps1`，或者在 PowerShell 中运行：

```powershell
.\upload_to_github_auto.ps1
```

### 步骤 2：按提示输入信息

脚本会依次询问：

1. **GitHub 用户名** - 您的 GitHub 账户名
2. **仓库名称** - 想要创建的仓库名称（例如：`icoinex-trading-bot`）
3. **仓库类型** - 选择公开或私有
4. **认证方式** - 推荐选择使用 Token（可以自动创建仓库）

### 步骤 3：获取 Personal Access Token（如果选择 Token 方式）

如果选择使用 Token，需要先获取：

1. 访问：https://github.com/settings/tokens
2. 点击 "Generate new token" -> "Generate new token (classic)"
3. 输入名称（例如：`icoinex-bot-upload`）
4. 选择过期时间
5. **重要**：勾选 `repo` 权限（完整仓库访问权限）
6. 点击 "Generate token"
7. **复制并保存**这个 token（只显示一次！）

### 步骤 4：完成

脚本会自动完成：
- ✅ 初始化 Git 仓库
- ✅ 配置远程仓库
- ✅ 自动创建 GitHub 仓库（如果使用 Token）
- ✅ 添加所有文件
- ✅ 提交更改
- ✅ 推送到 GitHub

## 需要的信息清单

在运行脚本前，准备好：

- [ ] GitHub 用户名
- [ ] 仓库名称
- [ ] 选择公开或私有
- [ ] Personal Access Token（如果选择 Token 方式）

## 注意事项

1. **首次使用 Git**：如果还没有配置 Git 用户信息，脚本会提示您输入名字和邮箱
2. **Token 权限**：确保 Token 有 `repo` 权限，才能自动创建仓库
3. **网络连接**：确保可以访问 GitHub
4. **仓库名称**：如果仓库已存在，脚本会使用现有仓库

## 其他脚本说明

- `upload_to_github_auto.ps1` - **推荐使用**，完全自动化，交互式输入
- `upload_to_github.ps1` - 需要手动编辑配置信息
- `upload_to_github_simple.bat` - 简化版，需要手动创建仓库

## 问题排查

### Git 未安装
- 下载安装：https://git-scm.com/download/win
- 安装后重启 PowerShell

### 推送失败
- 检查 Token 是否正确
- 检查 Token 是否有 `repo` 权限
- 检查网络连接
- 确认仓库名称是否正确

### 权限错误
- 确保 Token 有 `repo` 权限
- 如果使用 HTTPS，确保输入的是 Token 而不是密码

