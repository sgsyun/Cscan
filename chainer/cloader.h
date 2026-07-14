//
// Create by 青杉白衣 on 2023
// 加载/重走/分组 模块（支持原格式 + CLTF简单格式）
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

// CLTF 简单格式的单条链
template <class T>
struct simple_chain {
    char name[128];
    int count;
    int level;
    T base_offset;
    std::vector<T> offsets;
};

template <class T>
class loader : public ::chainer::format<T>
{
private:
    cprog_chain_info<T> bin_data_;

    // CLTF 简单格式
    bool is_simple_format_;
    std::vector<simple_chain<T>> simple_chains_;

    // 分组结果（按链数降序，失败组排最后）
    std::vector<group_info<T>> groups_;
    size_t total_count_;     // 总链数
    size_t failed_count_;    // 失败链数

    bool find_module_base(const char *name, int count, T &out);

    // ---- 原格式（树形）的递归函数 ----
    void walk_count(T current_p, int level, cprog_data<T> *dat,
                    std::unordered_map<T, size_t> &addr_count, size_t &failed);

    void walk_export(T current_p, int level, cprog_data<T> *dat,
                     T target_addr, cprog_sym<T> *sym, cprog_data<T> *top,
                     std::vector<cprog_data<T> *> &nodes, FILE *out, size_t &count);

    void walk_export_binary(T current_p, int level, cprog_data<T> *dat,
                            T target_addr, cprog_sym<T> *sym, cprog_data<T> *top,
                            std::vector<T> &offsets, FILE *out, size_t &count);

    // ---- 简单格式的处理 ----
    void walk_and_group_simple();
    void walk_export_simple(T target_addr, FILE *out, size_t &count);
    void walk_export_binary_simple(T target_addr, FILE *out, size_t &count);

public:
    loader();
    ~loader();

    // 加载 .bin 文件（自动检测原格式 / CLTF 简单格式）
    bool load_bin(const char *path);

    // 重走所有链并按最终地址分组（需先 get_target_mem）
    void walk_and_group();

    // 列出分组
    void list_groups();

    // 导出选中组到可读文本文件
    size_t export_group(int idx, const char *path);

    // 导出选中组到二进制文件（CLTF简单格式）
    size_t export_group_binary(int idx, const char *path);

    // 统计指向某地址的链数（不导出，只计数）
    size_t count_chains_for(T target_addr);

    size_t group_count() const { return groups_.size(); }
    size_t total_paths() const { return total_count_; }
    T group_addr(size_t i) const { return groups_[i].addr; }
};

} // namespace chainer

#include "cloader.hpp"
