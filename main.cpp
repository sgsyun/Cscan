#include "ccformat.h"
#include "ccscan.h"
#include "cloader.h"

#include <string>
#include <sstream>

// 读取一行输入（去掉末尾换行符）
static std::string get_line(const char *prompt)
{
    printf("%s", prompt);
    fflush(stdout);

    char buf[2048];
    if (fgets(buf, sizeof(buf), stdin) == nullptr)
        return "";

    size_t len = strlen(buf);
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r'))
        buf[--len] = 0;
    return buf;
}

// 解析十六进制地址（支持 0x 前缀）
static size_t parse_hex(const std::string &s, size_t def = 0)
{
    if (s.empty())
        return def;
    try {
        if (s.size() > 2 && (s[0] == '0') && (s[1] == 'x' || s[1] == 'X'))
            return std::stoull(s.substr(2), nullptr, 16);
        return std::stoull(s, nullptr, 16);
    } catch (...) {
        return def;
    }
}

static int parse_int(const std::string &s, int def = 0)
{
    if (s.empty())
        return def;
    try {
        return std::stoi(s);
    } catch (...) {
        return def;
    }
}

// =====================================================================
// 功能 1：扫描新指针链（原 main.cpp 逻辑的交互版）
// =====================================================================
static int scan_new_chain()
{
    printf("\n===== 扫描新指针链 =====\n");

    std::string pkg = get_line("输入进程包名（如 gg.pointers）: ");
    if (pkg.empty()) {
        printf("已取消\n");
        return -1;
    }

    memtool::base::target_pid = memtool::base::get_pid(pkg.c_str());
    if (memtool::base::target_pid == -1) {
        printf("通过包名获取 pid 失败\n");
        std::string pid_str = get_line("手动输入 pid（直接回车取消）: ");
        if (pid_str.empty())
            return -1;
        memtool::base::target_pid = parse_int(pid_str, -1);
        if (memtool::base::target_pid == -1) {
            printf("无效 pid\n");
            return -1;
        }
    }
    printf("pid: %d\n", memtool::base::target_pid);

    memtool::extend::get_target_mem();
    memtool::extend::set_mem_ranges(memtool::Anonymous + memtool::C_alloc + memtool::C_bss + memtool::C_data);

    int depth = parse_int(get_line("扫描深度（默认 10）: "), 10);

    std::string offset_str = get_line("每级最大偏移（默认 500，十六进制）: ");
    size_t offset = parse_hex(offset_str, 500);

    std::string addr_str = get_line("输入目标地址（十六进制，如 0x715334ED44）: ");
    if (addr_str.empty()) {
        printf("未输入地址，已取消\n");
        return -1;
    }
    size_t target_addr = parse_hex(addr_str, 0);
    if (target_addr == 0) {
        printf("无效地址\n");
        return -1;
    }

    std::string out_bin = get_line("输出 .bin 文件名（默认 chain.bin）: ");
    if (out_bin.empty())
        out_bin = "chain.bin";

    chainer::cscan<size_t> t;

    printf("预扫描所有指针...\n");
    printf("找到 %zu 个指针\n", t.get_pointers(0, 0, false, 10, 1 << 20));

    std::vector<size_t> addr = {target_addr};
    FILE *f = fopen(out_bin.c_str(), "wb+");
    if (f == nullptr) {
        printf("无法创建文件 %s\n", out_bin.c_str());
        return -1;
    }

    printf("扫描指针链（深度=%d 偏移=%zu）...\n", depth, offset);
    size_t count = t.scan_pointer_chain(addr, depth, offset, false, 0, f);
    fclose(f);

    printf("\n完成：找到 %zu 条链，已保存到 %s\n", count, out_bin.c_str());
    printf("可用功能 2 加载该 .bin 进行分组挑选\n");
    return 0;
}

// =====================================================================
// 功能 2：加载 .bin + 重走分组 + 挑选导出
// =====================================================================
static int load_and_pick()
{
    printf("\n===== 加载基址并分组挑选 =====\n");

    std::string pkg = get_line("输入进程包名（如 gg.pointers）: ");
    if (pkg.empty()) {
        printf("已取消\n");
        return -1;
    }

    memtool::base::target_pid = memtool::base::get_pid(pkg.c_str());
    if (memtool::base::target_pid == -1) {
        printf("通过包名获取 pid 失败\n");
        std::string pid_str = get_line("手动输入 pid（直接回车取消）: ");
        if (pid_str.empty())
            return -1;
        memtool::base::target_pid = parse_int(pid_str, -1);
        if (memtool::base::target_pid == -1) {
            printf("无效 pid\n");
            return -1;
        }
    }
    printf("pid: %d\n", memtool::base::target_pid);

    // 必须重新解析内存映射（这是重启后的当前进程状态）
    memtool::extend::get_target_mem();

    std::string bin_path = get_line("输入 .bin 文件路径（默认 chain.bin）: ");
    if (bin_path.empty())
        bin_path = "chain.bin";

    chainer::loader<size_t> ld;
    printf("加载 %s ...\n", bin_path.c_str());
    if (!ld.load_bin(bin_path.c_str())) {
        printf("加载失败：文件不存在或格式错误\n");
        return -1;
    }

    printf("开始重走链路（用当前进程内存验证每条链的最终指向）...\n");
    ld.walk_and_group();

    if (ld.total_paths() == 0) {
        printf(".bin 里没有链\n");
        return -1;
    }

    ld.list_groups();

    // 提示：链数最多的组通常就是正确链
    printf("提示：链数最多的组通常就是正确链（指向当前目标地址）\n");
    printf("命令：\n");
    printf("  [序号]  导出该组为可读文本\n");
    printf("  f       按地址过滤并保存（可选二进制/可读）\n");
    printf("  a       导出所有组（各一个文本文件）\n");
    printf("  q       返回主菜单\n");

    while (true) {
        std::string input = get_line("> ");
        if (input == "q" || input == "Q" || input.empty())
            break;

        if (input == "f" || input == "F") {
            // 按地址过滤
            std::string addr_str = get_line("输入要过滤的目标地址（十六进制）: ");
            if (addr_str.empty()) {
                printf("已取消\n");
                continue;
            }
            size_t target = parse_hex(addr_str, 0);
            if (target == 0) {
                printf("无效地址\n");
                continue;
            }

            size_t cnt = ld.count_chains_for(target);
            printf("找到 %zu 条指向 0x%lX 的链\n", cnt, target);

            if (cnt == 0) {
                printf("没有匹配的链，请检查地址是否在分组列表中\n");
                continue;
            }

            // 找到对应组序号
            int group_idx = -1;
            for (size_t i = 0; i < ld.group_count(); ++i) {
                if (ld.group_addr(i) == target) {
                    group_idx = (int)i;
                    break;
                }
            }

            printf("保存格式：\n");
            printf("  [1] 可读文本（.txt）\n");
            printf("  [2] 二进制（.bin）\n");
            std::string fmt = get_line("选择格式（默认 1）: ");
            if (fmt.empty())
                fmt = "1";

            std::string out_path = get_line("输出文件名: ");
            if (out_path.empty()) {
                out_path = (fmt == "2") ? "filtered.bin" : "filtered.txt";
            }

            if (fmt == "2") {
                size_t n = ld.export_group_binary(group_idx, out_path.c_str());
                printf("已保存 %zu 条链（二进制）到 %s\n", n, out_path.c_str());
            } else {
                size_t n = ld.export_group(group_idx, out_path.c_str());
                printf("已保存 %zu 条链（可读文本）到 %s\n", n, out_path.c_str());
            }
            continue;
        }

        if (input == "a" || input == "A") {
            std::string out_dir = get_line("导出目录前缀（默认 group_）: ");
            if (out_dir.empty())
                out_dir = "group_";

            size_t total = 0;
            for (size_t i = 0; i < ld.group_count(); ++i) {
                std::string fp = out_dir + std::to_string(i) + ".txt";
                printf("导出组 [%zu] -> %s\n", i, fp.c_str());
                total += ld.export_group((int)i, fp.c_str());
            }
            printf("总计导出 %zu 条链\n", total);
            continue;
        }

        int idx = parse_int(input, -1);
        if (idx < 0 || (size_t)idx >= ld.group_count()) {
            printf("序号超出范围（0 - %zu）\n", ld.group_count() - 1);
            continue;
        }

        std::string out_path = get_line("导出到文件（默认 export.txt）: ");
        if (out_path.empty())
            out_path = "export.txt";

        size_t n = ld.export_group(idx, out_path.c_str());
        printf("已导出 %zu 条链到 %s\n", n, out_path.c_str());
    }

    return 0;
}

// =====================================================================
// 主菜单
// =====================================================================
int main()
{
    printf("指针链扫描工具 v0.316（交互版）\n");
    printf("作者：青杉白衣\n\n");

    while (true) {
        printf("===== 主菜单 =====\n");
        printf("  [1] 扫描新指针链\n");
        printf("  [2] 加载 .bin 并分组挑选导出\n");
        printf("  [3] 退出\n");

        std::string choice = get_line("> ");
        if (choice == "1")
            scan_new_chain();
        else if (choice == "2")
            load_and_pick();
        else if (choice == "3" || choice == "q" || choice == "Q")
            break;
        else
            printf("无效选项\n");
    }

    return 0;
}
