//
// Create by 青杉白衣 on 2023
// 加载/重走/分组 模块（流式版，不展开所有链到内存）
//

#pragma once

#include "cformat.h"

#include <unordered_map>
#include <vector>
#include <algorithm>
#include <future>

namespace chainer
{

// 分组信息（只存计数，不存路径）
template <class T>
struct group_info {
    T addr;          // 最终指向地址（失败组为 0）
    size_t count;    // 组内链数
    bool failed;     // 是否为失败组
};

template <class T>
class loader : public ::chainer::format<T>
{
private:
    cprog_chain_info<T> bin_data_;

    // 分组结果（按链数降序，失败组排最后）
    std::vector<group_info<T>> groups_;
    size_t total_count_;     // 总链数
    size_t failed_count_;    // 失败链数

    bool find_module_base(const char *name, int count, T &out);

    // 递归统计：只计数最终地址，不存路径
    void walk_count(T current_p, int level, cprog_data<T> *dat,
                    std::unordered_map<T, size_t> &addr_count, size_t &failed);

    // 递归导出：流式输出指向 target_addr 的链（可读文本）
    void walk_export(T current_p, int level, cprog_data<T> *dat,
                     T target_addr, cprog_sym<T> *sym, cprog_data<T> *top,
                     std::vector<cprog_data<T> *> &nodes, FILE *out, size_t &count);

    // 递归导出：流式输出指向 target_addr 的链（二进制格式）
    void walk_export_binary(T current_p, int level, cprog_data<T> *dat,
                            T target_addr, cprog_sym<T> *sym, cprog_data<T> *top,
                            std::vector<T> &offsets, FILE *out, size_t &count);

public:
    loader();
    ~loader();

    // 加载 .bin 文件
    bool load_bin(const char *path);

    // 重走所有链并按最终地址分组（需先 get_target_mem）
    void walk_and_group();

    // 列出分组
    void list_groups();

    // 导出选中组到可读文本文件
    size_t export_group(int idx, const char *path);

    // 导出选中组到二进制文件（简单链列表格式）
    size_t export_group_binary(int idx, const char *path);

    // 统计指向某地址的链数（不导出，只计数）
    size_t count_chains_for(T target_addr);

    size_t group_count() const { return groups_.size(); }
    size_t total_paths() const { return total_count_; }
    T group_addr(size_t i) const { return groups_[i].addr; }
};

} // namespace chainer

#include "cloader.hpp"
