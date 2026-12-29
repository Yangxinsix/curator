#pragma once

// Group an existing edge array by center in linear time. Use the row
// boundaries as write cursors, then shift row ends back to row starts.
PyObject* py_csr_layout(PyObject*, PyObject* args) {
    PyObject* source = nullptr;
    Py_ssize_t rows = 0;
    if (!PyArg_ParseTuple(args, "On:csr_layout", &source, &rows)) {
        return nullptr;
    }
    constexpr Py_ssize_t width = sizeof(int64_t);
    if (rows < 0 || rows >= PY_SSIZE_T_MAX / width) {
        PyErr_SetString(PyExc_ValueError, "invalid CSR row count");
        return nullptr;
    }
    try {
        BufferView view(source, "centers");
        view.require_itemsize(width, "int64");
        if (view.ndim() != 1 || view.dim(0) > PY_SSIZE_T_MAX / width) {
            PyErr_SetString(PyExc_ValueError, "centers must be a vector");
            return nullptr;
        }
        const auto count = view.dim(0);
        const auto* centers = view.data<int64_t>();
        auto result = checked(PyTuple_New(2));
        auto* ptr = allocate<int64_t>(result.get(), 0, rows + 1);
        auto* order = allocate<int64_t>(result.get(), 1, count);
        {
            GilRelease release;
            std::fill_n(ptr, rows + 1, 0);
            for (Py_ssize_t e = 0; e < count; ++e) {
                const auto row = centers[e];
                if (row < 0 || row >= rows) {
                    throw std::invalid_argument("center outside CSR row range");
                }
                ++ptr[row + 1];
            }
            for (Py_ssize_t i = 0; i < rows; ++i) {
                ptr[i + 1] += ptr[i];
            }
            for (Py_ssize_t e = 0; e < count; ++e) {
                order[ptr[centers[e]]++] = e;
            }
            for (Py_ssize_t i = rows; i > 0; --i) {
                ptr[i] = ptr[i - 1];
            }
            ptr[0] = 0;
        }
        return result.release();
    } catch (const std::exception& e) {
        return translate_error(e);
    }
}

// Only arbitrary input graphs or an explicit reverse completion after a
// degree cap need this lookup. Keep the first row for each exact key. Store
// indices into the caller's buffers, never a copy of the edges or reverses.
template <typename Image>
void reverse_masks(const int64_t* edges, const Image* shifts, const int64_t* frame,
                   std::size_t count, uint8_t* keep, uint8_t* missing) {
    std::vector<std::size_t> slots(2 * count + 1, count);
    auto find = [&](std::size_t k, bool reverse) -> std::size_t& {
        const auto i = edges[2 * k + reverse];
        const auto j = edges[2 * k + !reverse];
        const auto* shift = shifts + 3 * k;
        // For integer images use unsigned arithmetic to define negation
        // without signed overflow. Floating shifts compare exactly (+0 == -0).
        const Image x = reverse ? -shift[0] : shift[0];
        const Image y = reverse ? -shift[1] : shift[1];
        const Image z = reverse ? -shift[2] : shift[2];
        const std::hash<Image> hash{};
        uint64_t h = uint64_t(frame[k]) * 49979687u + uint64_t(i) * 73856093u
                     + uint64_t(j) * 19349663u + hash(x) * 83492791u
                     + hash(y) * 15485863u + hash(z) * 32452843u;
        h = (h ^ (h >> 16)) * 73244475u;
        std::size_t bucket = (h ^ (h >> 16)) % slots.size();
        for (;;) {
            auto& row = slots[bucket];
            if (row == count || (frame[row] == frame[k] && edges[2 * row] == i
                    && edges[2 * row + 1] == j && shifts[3 * row] == x
                    && shifts[3 * row + 1] == y && shifts[3 * row + 2] == z)) {
                return row;
            }
            if (++bucket == slots.size()) bucket = 0;
        }
    };
    for (std::size_t k = 0; k < count; ++k) {
        auto& row = find(k, false);
        keep[k] = row == count;
        if (keep[k]) row = k;
    }
    for (std::size_t k = 0; k < count; ++k) {
        missing[k] = keep[k] && find(k, true) == count;
    }
}

PyObject* py_reverse_masks(PyObject*, PyObject* args) {
    PyObject *pairs, *images, *frames;
    int floating;
    if (!PyArg_ParseTuple(args, "OOOp:reverse_masks", &pairs, &images, &frames, &floating)) return nullptr;
    try {
        BufferView p(pairs, "edges"), s(images, "images"), f(frames, "frames");
        require_2d_shape(p, 2, "edges");
        require_2d_shape(s, 3, "images");
        p.require_itemsize(sizeof(int64_t), "int64");
        s.require_itemsize(sizeof(int64_t), floating ? "float64" : "int64");
        f.require_itemsize(sizeof(int64_t), "int64");
        if (f.ndim() != 1 || f.dim(0) != p.dim(0) || s.dim(0) != p.dim(0)) {
            throw std::invalid_argument("expected one image and frame index per edge");
        }
        const auto count = std::size_t(p.dim(0));
        auto result = checked(PyTuple_New(2));
        auto* keep = allocate<uint8_t>(result.get(), 0, count);
        auto* missing = allocate<uint8_t>(result.get(), 1, count);
        {
            GilRelease release;
            if (floating) {
                reverse_masks(p.data<int64_t>(), s.data<double>(), f.data<int64_t>(), count, keep, missing);
            } else {
                reverse_masks(p.data<int64_t>(), s.data<uint64_t>(), f.data<int64_t>(), count, keep, missing);
            }
        }
        return result.release();
    } catch (const std::exception& e) {
        return translate_error(e);
    }
}
