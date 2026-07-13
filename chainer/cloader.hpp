//
// Create by 青杉白衣 on 2023
// 加载/重走/分组 实现
//

#pragma once

#include "cloader.h"

template <class T>
chainer::loader<T>::loader()
{
}

template <class T>
chainer::loader<T>::~loader()
{
}

// 加载 .bin 文件，mmap 映射并解析
template <class T>
bool chainer::loader<T>::load_bin(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (f == nullptr)
        return false;

    bin_data_ = this->parse_cprog_bin_data(f); // 移动赋值，cprog_chain_info 析构时会 munmap
    fclose(f);

    return bin_data_.addr != nullptr && bin_data_.size > 0;
}

// 在当前进程的 vm_static_list 里查找匹配 name + count 的模块基址
template <class T>
bool chainer::loader<T>::find_module_base(const char *name, int count, T &out)
{
    for (auto vma : memtool::extend::vm_static_list) {
        if (vma->count == count && strcmp(vma->name, name) == 0) {
            out = vma->start;
            return true;
        }
    }
    return false;
}

// 递归重走一条链的所有分支
// current_p: 当前已经走到的地址（即下一层偏移要加到的基址）
// level:     当前节点所在的层级（0 表示叶子，直接落点）
// dat:       当前节点
// nodes:     从顶层下一层到当前节点的路径（用于导出时回溯偏移）
template <class T>
void chainer::loader<T>::walk_recursive(T current_p, int level, cprog_data<T> *dat,
                                        cprog_sym<T> *sym, cprog_data<T> *top,
                                        std::vector<cprog_data<T> *> &nodes)
{
    if (level == 0) {
        // current_p 已经是最终地址（最后一个偏移不读指针）
        paths_.push_back({sym, top, nodes, current_p, true});
        return;
    }

    // 读 current_p 处的指针，得到下一层基址
    T v;
    long ret = memtool::base::readv<T>(current_p, &v);
    if (ret <= 0) {
        // 缺页/不可读，归入失败组
        paths_.push_back({sym, top, nodes, 0, false});
        return;
    }

    auto &contents = bin_data_.contents;
    for (uint32_t i = dat->start; i < dat->end; ++i) {
        auto *child = &contents[level - 1][i];
        // 偏移 = child->address - dat->value（扫描时记录的不变量）
        T offset = child->address - dat->value;
        nodes.push_back(child);
        walk_recursive(v + offset, level - 1, child, sym, top, nodes);
        nodes.pop_back();
    }
}

// 遍历 .bin 里所有顶层节点，启动重走
template <class T>
void chainer::loader<T>::walk_top()
{
    for (auto &sym_integr : bin_data_.syms) {
        auto *sym = sym_integr.sym;

        T base;
        bool found = find_module_base(sym->name, sym->count, base);

        for (auto &top : sym_integr.data) {
            if (!found) {
                // 模块在当前进程里找不到，整条链失败
                paths_.push_back({sym, &top, {}, 0, false});
                continue;
            }

            // 首偏移 = top.address - sym->start（扫描时的，不变量）
            T p0 = base + (top.address - sym->start);
            std::vector<cprog_data<T> *> nodes;
            walk_recursive(p0, sym->level, &top, sym, &top, nodes);
        }
    }
}

template <class T>
void chainer::loader<T>::walk_and_group()
{
    paths_.clear();
    groups_.clear();
    group_addrs_.clear();
    group_failed_.clear();

    walk_top();

    // 按最终地址分组
    std::map<T, std::vector<size_t>> addr_map;
    std::vector<size_t> failed;

    for (size_t i = 0; i < paths_.size(); ++i) {
        if (paths_[i].ok) {
            addr_map[paths_[i].final_addr].push_back(i);
        } else {
            failed.push_back(i);
        }
    }

    // 按组内链数降序
    std::vector<std::pair<T, std::vector<size_t>>> sorted(addr_map.begin(), addr_map.end());
    std::sort(sorted.begin(), sorted.end(),
              [](auto &a, auto &b) { return a.second.size() > b.second.size(); });

    for (auto &g : sorted) {
        groups_.push_back(std::move(g.second));
        group_addrs_.push_back(g.first);
        group_failed_.push_back(false);
    }

    // 失败组排最后
    if (!failed.empty()) {
        groups_.push_back(std::move(failed));
        group_addrs_.push_back(0);
        group_failed_.push_back(true);
    }
}

template <class T>
void chainer::loader<T>::list_groups()
{
    printf("\n===== 分组列表（按链数降序）=====\n");
    printf("共 %zu 条链，分为 %zu 组\n\n", paths_.size(), groups_.size());

    for (size_t i = 0; i < groups_.size(); ++i) {
        if (group_failed_[i]) {
            printf("  [%zu] (失败组)                  %zu 条链\n", i, groups_[i].size());
        } else {
            printf("  [%zu] 指向 0x%lX   %zu 条链\n", i, (size_t)group_addrs_[i], groups_[i].size());
        }
    }
    printf("\n");
}

template <class T>
size_t chainer::loader<T>::export_group(int idx, FILE *out)
{
    if (idx < 0 || (size_t)idx >= groups_.size() || out == nullptr)
        return 0;

    size_t count = 0;
    char buf[2048];

    for (size_t path_idx : groups_[idx]) {
        auto &p = paths_[path_idx];
        int n = 0;

        // 模块名[count] + 首偏移
        n += sprintf(buf + n, "%s[%d] + 0x%lX", p.sym->name, p.sym->count,
                     (size_t)(p.top->address - p.sym->start));

        // 每层偏移：node.address - prev.value
        cprog_data<T> *prev = p.top;
        for (auto *node : p.nodes) {
            n += sprintf(buf + n, " -> + 0x%lX", (size_t)(node->address - prev->value));
            prev = node;
        }

        // 最终地址（重走后的当前指向）
        if (p.ok) {
            n += sprintf(buf + n, " = 0x%lX\n", (size_t)p.final_addr);
        } else {
            n += sprintf(buf + n, " = (FAILED)\n");
        }

        fwrite(buf, n, 1, out);
        ++count;
    }

    fflush(out);
    return count;
}

template <class T>
size_t chainer::loader<T>::export_group(int idx, const char *path)
{
    FILE *f = fopen(path, "w");
    if (f == nullptr)
        return 0;
    size_t count = export_group(idx, f);
    fclose(f);
    return count;
}
