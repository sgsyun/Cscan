//
// Create by 青杉白衣 on 2023
// 加载/重走/分组 实现（支持原格式 + CLTF简单格式）
//

#pragma once

#include "cloader.h"

#include <unordered_map>
#include <atomic>
#include <sys/syscall.h>
#include <unistd.h>

// CLTF 文件头 magic = "CLTF"
static const uint32_t CLTF_MAGIC = 0x46544C43;

// 批量读指针：用 process_vm_readv 一次读多个地址
template <class T>
static void batch_read_pointers(const std::vector<T> &addrs, std::vector<T> &values, std::vector<bool> &ok)
{
    size_t n = addrs.size();
    values.assign(n, 0);
    ok.assign(n, false);

    const size_t BATCH = 512;
    iovec local[BATCH], remote[BATCH];

    for (size_t base = 0; base < n; base += BATCH) {
        size_t cnt = std::min(BATCH, n - base);

        for (size_t i = 0; i < cnt; i++) {
            local[i].iov_base = &values[base + i];
            local[i].iov_len = sizeof(T);
            remote[i].iov_base = reinterpret_cast<void *>(addrs[base + i]);
            remote[i].iov_len = sizeof(T);
        }

        long ret = syscall(SYS_process_vm_readv, memtool::base::target_pid,
                           local, cnt, remote, cnt, 0);

        if (ret == (long)(cnt * sizeof(T))) {
            for (size_t i = 0; i < cnt; i++)
                ok[base + i] = true;
        } else {
            for (size_t i = 0; i < cnt; i++) {
                long r = memtool::base::readv<T>(addrs[base + i], &values[base + i]);
                ok[base + i] = (r > 0);
            }
        }
    }
}

// 计算从某节点开始的子树链数
template <class T>
static size_t subtree_chain_count(std::vector<utils::varray<chainer::cprog_data<T>>> &contents,
                                  chainer::cprog_data<T> *dat, int level)
{
    size_t subtree = 1;
    auto *d = dat;
    for (int l = level; l > 0; l--) {
        size_t cnt = d->end - d->start;
        subtree *= cnt;
        if (cnt > 0)
            d = &contents[l - 1][d->start];
    }
    return subtree;
}

template <class T>
chainer::loader<T>::loader() : is_simple_format_(false), total_count_(0), failed_count_(0)
{
}

template <class T>
chainer::loader<T>::~loader()
{
}

// 加载 .bin 文件（自动检测格式）
template <class T>
bool chainer::loader<T>::load_bin(const char *path)
{
    FILE *f = fopen(path, "rb+");
    if (f == nullptr)
        return false;

    struct stat st;
    if (fstat(fileno(f), &st) != 0) {
        fclose(f);
        return false;
    }
    printf("文件大小: %ld 字节 (%.1f MB)\n", (long)st.st_size, st.st_size / 1048576.0);

    // 读前4字节检测格式
    uint32_t magic = 0;
    if (fread(&magic, sizeof(magic), 1, f) != 1) {
        fclose(f);
        return false;
    }
    fseek(f, 0, SEEK_SET);

    if (magic == CLTF_MAGIC) {
        // CLTF 简单格式
        is_simple_format_ = true;

        uint32_t version, ptr_size;
        uint64_t chain_count;

        fread(&magic, sizeof(magic), 1, f);
        fread(&version, sizeof(version), 1, f);
        fread(&chain_count, sizeof(chain_count), 1, f);
        fread(&ptr_size, sizeof(ptr_size), 1, f);

        printf("CLTF 格式: 版本=%u, 链数=%llu, 指针大小=%u\n",
               version, (unsigned long long)chain_count, ptr_size);

        simple_chains_.clear();
        simple_chains_.reserve(chain_count);

        for (uint64_t i = 0; i < chain_count; ++i) {
            simple_chain<T> ch;
            fread(ch.name, 128, 1, f);
            fread(&ch.count, sizeof(int), 1, f);
            fread(&ch.level, sizeof(int), 1, f);
            fread(&ch.base_offset, sizeof(T), 1, f);

            ch.offsets.resize(ch.level);
            for (int j = 0; j < ch.level; ++j)
                fread(&ch.offsets[j], sizeof(T), 1, f);

            simple_chains_.push_back(std::move(ch));
        }

        fclose(f);
        printf("加载成功: %zu 条链\n", simple_chains_.size());
        return true;
    }

    // 原格式
    is_simple_format_ = false;
    bin_data_ = this->parse_cprog_bin_data(f);
    fclose(f);

    if (bin_data_.addr == nullptr || bin_data_.addr == MAP_FAILED || bin_data_.size == 0) {
        printf("mmap 失败或文件为空\n");
        bin_data_.addr = nullptr;
        bin_data_.size = 0;
        return false;
    }

    printf("加载成功: %zu 个模块组, %d 层\n",
           bin_data_.syms.size(), (int)bin_data_.contents.size());
    return true;
}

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

// ===================== 简单格式的处理 =====================

template <class T>
void chainer::loader<T>::walk_and_group_simple()
{
    groups_.clear();
    total_count_ = 0;
    failed_count_ = 0;

    std::unordered_map<T, size_t> addr_count;

    for (auto &ch : simple_chains_) {
        T base;
        if (!find_module_base(ch.name, ch.count, base)) {
            failed_count_++;
            continue;
        }

        T p = base + ch.base_offset;
        bool ok = true;

        // 逐层读指针（最后一层不读）
        for (int i = 0; i < ch.level; ++i) {
            T v;
            long ret = memtool::base::readv<T>(p, &v);
            if (ret <= 0) {
                ok = false;
                break;
            }
            p = v + ch.offsets[i];
        }

        if (!ok) {
            failed_count_++;
        } else {
            addr_count[p]++;
        }
    }

    total_count_ = failed_count_;
    for (auto &p : addr_count)
        total_count_ += p.second;

    std::vector<std::pair<T, size_t>> sorted(addr_count.begin(), addr_count.end());
    std::sort(sorted.begin(), sorted.end(),
              [](auto &a, auto &b) { return a.second > b.second; });

    for (auto &g : sorted)
        groups_.push_back({g.first, g.second, false});

    if (failed_count_ > 0)
        groups_.push_back({0, failed_count_, true});
}

template <class T>
void chainer::loader<T>::walk_export_simple(T target_addr, FILE *out, size_t &count)
{
    for (auto &ch : simple_chains_) {
        T base;
        if (!find_module_base(ch.name, ch.count, base))
            continue;

        T p = base + ch.base_offset;
        bool ok = true;

        for (int i = 0; i < ch.level; ++i) {
            T v;
            long ret = memtool::base::readv<T>(p, &v);
            if (ret <= 0) {
                ok = false;
                break;
            }
            p = v + ch.offsets[i];
        }

        if (!ok || p != target_addr)
            continue;

        char buf[2048];
        int n = sprintf(buf, "%s[%d] + 0x%lX", ch.name, ch.count, (size_t)ch.base_offset);
        for (auto off : ch.offsets)
            n += sprintf(buf + n, " -> + 0x%lX", (size_t)off);
        n += sprintf(buf + n, " = 0x%lX\n", (size_t)p);
        fwrite(buf, n, 1, out);
        ++count;
    }
}

template <class T>
void chainer::loader<T>::walk_export_binary_simple(T target_addr, FILE *out, size_t &count)
{
    // 先收集匹配的链
    std::vector<simple_chain<T> *> matched;
    for (auto &ch : simple_chains_) {
        T base;
        if (!find_module_base(ch.name, ch.count, base))
            continue;

        T p = base + ch.base_offset;
        bool ok = true;

        for (int i = 0; i < ch.level; ++i) {
            T v;
            long ret = memtool::base::readv<T>(p, &v);
            if (ret <= 0) {
                ok = false;
                break;
            }
            p = v + ch.offsets[i];
        }

        if (ok && p == target_addr)
            matched.push_back(&ch);
    }

    // 写文件头
    uint32_t magic = CLTF_MAGIC;
    uint32_t version = 1;
    uint64_t chain_count = matched.size();
    uint32_t ptr_size = sizeof(T);

    fwrite(&magic, sizeof(magic), 1, out);
    fwrite(&version, sizeof(version), 1, out);
    fwrite(&chain_count, sizeof(chain_count), 1, out);
    fwrite(&ptr_size, sizeof(ptr_size), 1, out);

    // 写每条链
    for (auto *ch : matched) {
        fwrite(ch->name, 128, 1, out);
        fwrite(&ch->count, sizeof(int), 1, out);
        fwrite(&ch->level, sizeof(int), 1, out);
        fwrite(&ch->base_offset, sizeof(T), 1, out);
        for (auto off : ch->offsets)
            fwrite(&off, sizeof(T), 1, out);
        ++count;
    }
}

// ===================== 原格式（树形）的处理 =====================

template <class T>
void chainer::loader<T>::walk_count(T, int, cprog_data<T> *,
                                    std::unordered_map<T, size_t> &, size_t &)
{
    // 不再使用，保留空实现
}

template <class T>
void chainer::loader<T>::walk_and_group()
{
    if (is_simple_format_) {
        walk_and_group_simple();
        return;
    }

    groups_.clear();
    total_count_ = 0;
    failed_count_ = 0;

    auto &contents = bin_data_.contents;
    int max_level = contents.size();

    using frontier_t = std::unordered_map<T, std::vector<std::pair<cprog_data<T> *, size_t>>>;

    frontier_t frontier;

    for (auto &sym_integr : bin_data_.syms) {
        auto *sym = sym_integr.sym;
        T base;
        bool found = find_module_base(sym->name, sym->count, base);

        for (size_t i = 0; i < sym_integr.data.size(); ++i) {
            auto *top = &sym_integr.data[i];

            if (!found) {
                failed_count_ += subtree_chain_count(contents, top, sym->level);
                continue;
            }

            T p0 = base + (top->address - sym->start);
            frontier[p0].push_back({top, 1});
        }
    }

    printf("起始地址数: %zu (去重后)\n", frontier.size());

    for (int level = max_level; level > 0; level--) {
        std::vector<T> addrs;
        addrs.reserve(frontier.size());
        for (auto &kv : frontier)
            addrs.push_back(kv.first);

        printf("\r层 %d: %zu 个不同地址, 批量读取...", level, addrs.size());
        fflush(stdout);

        std::vector<T> values;
        std::vector<bool> ok;
        batch_read_pointers(addrs, values, ok);

        frontier_t next;
        next.reserve(frontier.size() * 4);

        for (size_t i = 0; i < addrs.size(); i++) {
            T addr = addrs[i];

            if (!ok[i]) {
                for (auto &p : frontier[addr]) {
                    failed_count_ += subtree_chain_count(contents, p.first, level) * p.second;
                }
                continue;
            }

            T v = values[i];
            for (auto &p : frontier[addr]) {
                auto *dat = p.first;
                size_t weight = p.second;

                for (uint32_t j = dat->start; j < dat->end; j++) {
                    auto *child = &contents[level - 1][j];
                    T offset = child->address - dat->value;
                    T p_next = v + offset;
                    next[p_next].push_back({child, weight});
                }
            }
        }

        frontier = std::move(next);
    }

    printf("\r%-40s\n", "完成");
    fflush(stdout);

    std::unordered_map<T, size_t> result;
    for (auto &kv : frontier) {
        size_t total_weight = 0;
        for (auto &p : kv.second)
            total_weight += p.second;
        result[kv.first] += total_weight;
    }

    total_count_ = failed_count_;
    for (auto &p : result)
        total_count_ += p.second;

    std::vector<std::pair<T, size_t>> sorted(result.begin(), result.end());
    std::sort(sorted.begin(), sorted.end(),
              [](auto &a, auto &b) { return a.second > b.second; });

    for (auto &g : sorted)
        groups_.push_back({g.first, g.second, false});

    if (failed_count_ > 0)
        groups_.push_back({0, failed_count_, true});
}

template <class T>
void chainer::loader<T>::list_groups()
{
    printf("\n===== 分组列表（按链数降序）=====\n");
    printf("共 %zu 条链，分为 %zu 组\n\n", total_count_, groups_.size());

    for (size_t i = 0; i < groups_.size(); ++i) {
        auto &g = groups_[i];
        if (g.failed) {
            printf("  [%zu] (失败组)                    %zu 条链\n", i, g.count);
        } else {
            printf("  [%zu] 指向 0x%lX   %zu 条链\n", i, (size_t)g.addr, g.count);
        }
    }
    printf("\n");
}

// 递归导出可读文本（原格式）
template <class T>
void chainer::loader<T>::walk_export(T current_p, int level, cprog_data<T> *dat,
                                     T target_addr, cprog_sym<T> *sym, cprog_data<T> *top,
                                     std::vector<cprog_data<T> *> &nodes, FILE *out, size_t &count)
{
    if (level == 0) {
        if (current_p == target_addr) {
            char buf[2048];
            int n = 0;

            n += sprintf(buf + n, "%s[%d] + 0x%lX", sym->name, sym->count,
                         (size_t)(top->address - sym->start));

            cprog_data<T> *prev = top;
            for (auto *node : nodes) {
                n += sprintf(buf + n, " -> + 0x%lX", (size_t)(node->address - prev->value));
                prev = node;
            }

            n += sprintf(buf + n, " = 0x%lX\n", (size_t)current_p);
            fwrite(buf, n, 1, out);
            ++count;
        }
        return;
    }

    T v;
    long ret = memtool::base::readv<T>(current_p, &v);
    if (ret <= 0)
        return;

    auto &contents = bin_data_.contents;
    for (uint32_t i = dat->start; i < dat->end; ++i) {
        auto *child = &contents[level - 1][i];
        T offset = child->address - dat->value;
        nodes.push_back(child);
        walk_export(v + offset, level - 1, child, target_addr, sym, top, nodes, out, count);
        nodes.pop_back();
    }
}

// 递归导出二进制（原格式）
template <class T>
void chainer::loader<T>::walk_export_binary(T current_p, int level, cprog_data<T> *dat,
                                            T target_addr, cprog_sym<T> *sym, cprog_data<T> *top,
                                            std::vector<T> &offsets, FILE *out, size_t &count)
{
    if (level == 0) {
        if (current_p == target_addr) {
            fwrite(sym->name, 128, 1, out);
            fwrite(&sym->count, sizeof(int), 1, out);
            fwrite(&sym->level, sizeof(int), 1, out);

            T base_offset = top->address - sym->start;
            fwrite(&base_offset, sizeof(T), 1, out);

            for (auto off : offsets)
                fwrite(&off, sizeof(T), 1, out);

            ++count;
        }
        return;
    }

    T v;
    long ret = memtool::base::readv<T>(current_p, &v);
    if (ret <= 0)
        return;

    auto &contents = bin_data_.contents;
    for (uint32_t i = dat->start; i < dat->end; ++i) {
        auto *child = &contents[level - 1][i];
        T offset = child->address - dat->value;
        offsets.push_back(offset);
        walk_export_binary(v + offset, level - 1, child, target_addr, sym, top, offsets, out, count);
        offsets.pop_back();
    }
}

// 导出选中组到可读文本
template <class T>
size_t chainer::loader<T>::export_group(int idx, const char *path)
{
    if (idx < 0 || (size_t)idx >= groups_.size())
        return 0;

    auto &g = groups_[idx];

    FILE *f = fopen(path, "w");
    if (f == nullptr) {
        printf("无法创建文件 %s\n", path);
        return 0;
    }

    if (g.failed) {
        printf("失败组无法导出\n");
        fclose(f);
        return 0;
    }

    printf("导出指向 0x%lX 的 %zu 条链...\n", (size_t)g.addr, g.count);

    size_t count = 0;

    if (is_simple_format_) {
        walk_export_simple(g.addr, f, count);
    } else {
        std::vector<cprog_data<T> *> nodes;
        for (auto &sym_integr : bin_data_.syms) {
            auto *sym = sym_integr.sym;

            T base;
            bool found = find_module_base(sym->name, sym->count, base);
            if (!found)
                continue;

            for (auto &top : sym_integr.data) {
                T p0 = base + (top.address - sym->start);
                nodes.clear();
                walk_export(p0, sym->level, &top, g.addr, sym, &top, nodes, f, count);
            }
        }
    }

    fflush(f);
    fclose(f);

    printf("已导出 %zu 条链到 %s\n", count, path);
    return count;
}

// 导出选中组为二进制（CLTF格式）
template <class T>
size_t chainer::loader<T>::export_group_binary(int idx, const char *path)
{
    if (idx < 0 || (size_t)idx >= groups_.size())
        return 0;

    auto &g = groups_[idx];

    FILE *f = fopen(path, "wb");
    if (f == nullptr) {
        printf("无法创建文件 %s\n", path);
        return 0;
    }

    if (g.failed) {
        printf("失败组无法导出\n");
        fclose(f);
        return 0;
    }

    printf("导出指向 0x%lX 的 %zu 条链（二进制）...\n", (size_t)g.addr, g.count);

    size_t count = 0;

    if (is_simple_format_) {
        walk_export_binary_simple(g.addr, f, count);
    } else {
        // 写文件头
        uint32_t magic = CLTF_MAGIC;
        uint32_t version = 1;
        uint64_t chain_count = g.count;
        uint32_t ptr_size = sizeof(T);

        fwrite(&magic, sizeof(magic), 1, f);
        fwrite(&version, sizeof(version), 1, f);
        fwrite(&chain_count, sizeof(chain_count), 1, f);
        fwrite(&ptr_size, sizeof(ptr_size), 1, f);

        std::vector<T> offsets;
        for (auto &sym_integr : bin_data_.syms) {
            auto *sym = sym_integr.sym;

            T base;
            bool found = find_module_base(sym->name, sym->count, base);
            if (!found)
                continue;

            for (auto &top : sym_integr.data) {
                T p0 = base + (top.address - sym->start);
                offsets.clear();
                walk_export_binary(p0, sym->level, &top, g.addr, sym, &top, offsets, f, count);
            }
        }
    }

    fflush(f);
    fclose(f);

    printf("已导出 %zu 条链到 %s\n", count, path);
    return count;
}

// 统计指向某地址的链数
template <class T>
size_t chainer::loader<T>::count_chains_for(T target_addr)
{
    for (auto &g : groups_) {
        if (!g.failed && g.addr == target_addr)
            return g.count;
    }
    return 0;
}
