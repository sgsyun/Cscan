//
// Create by 青杉白衣 on 2023
// 加载/重走/分组 实现（多线程版）
//

#pragma once

#include "cloader.h"

#include <unordered_map>
#include <atomic>

template <class T>
chainer::loader<T>::loader() : total_count_(0), failed_count_(0)
{
}

template <class T>
chainer::loader<T>::~loader()
{
}

// 加载 .bin 文件
template <class T>
bool chainer::loader<T>::load_bin(const char *path)
{
    FILE *f = fopen(path, "rb+"); // 必须 rb+：parse_cprog_bin_data 内部用 PROT_WRITE mmap
    if (f == nullptr)
        return false;

    struct stat st;
    if (fstat(fileno(f), &st) != 0) {
        fclose(f);
        return false;
    }
    printf("文件大小: %ld 字节 (%.1f MB)\n", (long)st.st_size, st.st_size / 1048576.0);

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

// 递归统计：只计数最终地址（线程内调用，用线程本地 map）
template <class T>
void chainer::loader<T>::walk_count(T current_p, int level, cprog_data<T> *dat,
                                    std::unordered_map<T, size_t> &addr_count, size_t &failed)
{
    if (level == 0) {
        addr_count[current_p]++;
        return;
    }

    T v;
    long ret = memtool::base::readv<T>(current_p, &v);
    if (ret <= 0) {
        // 缺页：整棵子树计入失败
        size_t subtree = 1;
        auto *d = dat;
        for (int l = level; l > 0; l--) {
            size_t cnt = d->end - d->start;
            subtree *= cnt;
            if (cnt > 0)
                d = &bin_data_.contents[l - 1][d->start];
        }
        failed += subtree;
        return;
    }

    auto &contents = bin_data_.contents;
    for (uint32_t i = dat->start; i < dat->end; ++i) {
        auto *child = &contents[level - 1][i];
        T offset = child->address - dat->value;
        walk_count(v + offset, level - 1, child, addr_count, failed);
    }
}

// 重走所有链并分组（多线程）
template <class T>
void chainer::loader<T>::walk_and_group()
{
    groups_.clear();
    total_count_ = 0;
    failed_count_ = 0;

    // 收集所有顶层任务：(sym指针, top数据指针, top在data中的索引)
    struct task_t {
        cprog_sym<T> *sym;
        utils::varray<cprog_data<T>> *data;
        size_t index;
        T base;
        bool found;
    };
    std::vector<task_t> tasks;

    for (auto &sym_integr : bin_data_.syms) {
        auto *sym = sym_integr.sym;
        T base;
        bool found = find_module_base(sym->name, sym->count, base);

        for (size_t i = 0; i < sym_integr.data.size(); ++i) {
            tasks.push_back({sym, &sym_integr.data, i, base, found});
        }
    }

    printf("共 %zu 个顶层任务，多线程重走...\n", tasks.size());

    // 按块分发给线程池
    const size_t CHUNK = 64; // 每块任务数
    size_t total_chunks = (tasks.size() + CHUNK - 1) / CHUNK;
    std::atomic<size_t> done_chunks{0};

    // 每个线程一个本地 map，最后合并
    std::vector<std::unordered_map<T, size_t>> local_maps(total_chunks);
    std::vector<size_t> local_failed(total_chunks, 0);

    auto process_chunk = [this, &tasks, &local_maps, &local_failed, &done_chunks, total_chunks]
                         (size_t start, size_t end) {
        auto &m = local_maps[start / CHUNK]; // 用块索引对应
        size_t &f = local_failed[start / CHUNK];

        for (size_t i = start; i < end; ++i) {
            auto &t = tasks[i];
            if (!t.found) {
                size_t subtree = 1;
                auto *d = &(*t.data)[t.index];
                for (int l = t.sym->level; l > 0; l--) {
                    size_t cnt = d->end - d->start;
                    subtree *= cnt;
                    if (cnt > 0)
                        d = &bin_data_.contents[l - 1][d->start];
                }
                f += subtree;
                continue;
            }

            auto *top = &(*t.data)[t.index];
            T p0 = t.base + (top->address - t.sym->start);
            walk_count(p0, t.sym->level, top, m, f);
        }

        size_t done = ++done_chunks;
        if (done % 10 == 0 || done == total_chunks) {
            printf("\r重走进度: %zu/%zu 块...", done, total_chunks);
            fflush(stdout);
        }
    };

    // 提交所有块到线程池
    std::vector<std::future<void>> futures;
    for (size_t s = 0; s < tasks.size(); s += CHUNK) {
        size_t e = std::min(s + CHUNK, tasks.size());
        futures.emplace_back(utils::thread_pool->pushpool(process_chunk, s, e));
    }
    utils::thread_pool->wait();

    printf("\n合并结果...\n");

    // 合并所有本地 map
    std::unordered_map<T, size_t> merged;
    for (auto &m : local_maps) {
        for (auto &p : m) {
            merged[p.first] += p.second;
        }
    }
    for (auto f : local_failed) {
        failed_count_ += f;
    }

    // 统计总数
    total_count_ = failed_count_;
    for (auto &p : merged)
        total_count_ += p.second;

    // 按链数降序排序
    std::vector<std::pair<T, size_t>> sorted(merged.begin(), merged.end());
    std::sort(sorted.begin(), sorted.end(),
              [](auto &a, auto &b) { return a.second > b.second; });

    for (auto &g : sorted) {
        groups_.push_back({g.first, g.second, false});
    }

    if (failed_count_ > 0) {
        groups_.push_back({0, failed_count_, true});
    }
}

// 列出分组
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

// 递归导出：流式输出指向 target_addr 的链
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

// 导出选中组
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
        printf("失败组无法导出（链路中有缺页/不可读的指针）\n");
        fclose(f);
        return 0;
    }

    printf("导出指向 0x%lX 的 %zu 条链...\n", (size_t)g.addr, g.count);

    size_t count = 0;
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

    fflush(f);
    fclose(f);

    printf("已导出 %zu 条链到 %s\n", count, path);
    return count;
}
