//
// Create by 青杉白衣 on 2023
// 加载/重走/分组 模块
//

#pragma once

#include "cformat.h"

#include <map>
#include <vector>
#include <algorithm>

namespace chainer
{

// 一条完整的链路径（从顶层模块到叶子）
template <class T>
struct chain_path {
    cprog_sym<T> *sym;                   // 所属模块信息
    cprog_data<T> *top;                  // 顶层节点（level=sym->level）
    std::vector<cprog_data<T> *> nodes;  // 中间节点（level=sym->level-1 .. 0），nodes.back() 是叶子
    T final_addr;                        // 重走后的最终指向地址
    bool ok;                             // 重走是否成功（读指针失败则 false）
};

template <class T>
class loader : public ::chainer::format<T>
{
private:
    cprog_chain_info<T> bin_data_;

    std::vector<chain_path<T>> paths_;            // 所有链
    std::vector<std::vector<size_t>> groups_;     // 按最终地址分组的 path 索引
    std::vector<T> group_addrs_;                  // 每组对应的最终地址
    std::vector<bool> group_failed_;              // 该组是否为失败组

    bool find_module_base(const char *name, int count, T &out);

    void walk_top();

    void walk_recursive(T current_p, int level, cprog_data<T> *dat,
                        cprog_sym<T> *sym, cprog_data<T> *top,
                        std::vector<cprog_data<T> *> &nodes);

public:
    loader();

    ~loader();

    // 加载 .bin 文件
    bool load_bin(const char *path);

    // 重走所有链并按最终地址分组（需先 get_target_mem）
    void walk_and_group();

    // 列出分组（按链数降序，失败组排最后）
    void list_groups();

    // 导出选中组到文件
    size_t export_group(int idx, FILE *out);
    size_t export_group(int idx, const char *path);

    size_t group_count() const { return groups_.size(); }
    size_t total_paths() const { return paths_.size(); }
};

} // namespace chainer

#include "cloader.hpp"
