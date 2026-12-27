class WindowsIcedPortablePackaging {
  static kind = "module";
  static tags = ["packaging","windows","portable","iced","release","smart_search","hermitcrab","ops"];
  static anchors = ["scripts/package-windows-iced.ps1","desktop-iced/Cargo.toml"];
  static rules = [
    "scripts/package-windows-iced.ps1 产出 Windows 免安装绿色包：release 构建 quickagent-iced.exe 与 6 个内置 Office 插件服务（bundled_plugins/*/bin/*.exe），并输出 dist/QuickAgent-<版本>-Windows-x64-portable 目录与同名 .zip 两种形态。",
    "-IncludeSmartSearch 会把 models/hermitcrab/ 下的 .hce1（HCE1 表面编码）与 .hcom1（HCOM1 算子大脑）权重一并打进包内，解压即用；要交付带寄居蟹的绿色包必须带此开关，并在打包后核对包内权重与 smart_search 清单是否齐全。",
    "-SkipInstaller 跳过安装器，只生成绿色目录与 .zip，适合直接交付解压即用的免安装包。",
    "全量 release 打包耗时很长，长跑命令可能先触发 shell 空闲轮询超时（SHELL_POLL_IDLE_TIMEOUT）；这表示轮询等待超限而非构建失败，应先确认构建进程与 dist 产物状态，不要立刻重复启动同一份打包命令。",
    "重新打包前先清理 dist 下旧的同名版本目录与 zip，避免新旧产物混杂；若旧目录正被运行中的实例占用则无法删除，需要先切换到新包并退出旧实例再手动删除。"
  ];
  static summary = "QuickAgent Windows 绿色免安装包的打包方式：package-windows-iced.ps1 用 release 构建主程序与内置 Office 插件服务，-IncludeSmartSearch 打入 models/hermitcrab 的 .hce1/.hcom1 权重，-SkipInstaller 只出绿色目录与 zip；长构建触发空闲轮询超时不等于构建失败。";
}