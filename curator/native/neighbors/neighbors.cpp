#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cstring>
#include <functional>
#include <memory>
#include <string>

#include "cpu_search.h"

namespace {

class BufferView {
public:
    BufferView(PyObject* obj, const char* name) : name_(name) {
        if (PyObject_GetBuffer(obj, &view_, PyBUF_ND | PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) < 0) {
            throw std::runtime_error(std::string("failed to acquire contiguous buffer for ") + name_);
        }
        active_ = true;
    }

    ~BufferView() {
        if (active_) {
            PyBuffer_Release(&view_);
        }
    }

    BufferView(const BufferView&) = delete;
    BufferView& operator=(const BufferView&) = delete;

    int ndim() const {
        return view_.ndim;
    }

    Py_ssize_t dim(int index) const {
        return view_.shape[index];
    }

    void require_itemsize(Py_ssize_t itemsize, const char* dtype_name) const {
        const char* fmt = view_.format ? view_.format : "";
        if (*fmt == '@' || *fmt == '=' || *fmt == (PY_LITTLE_ENDIAN ? '<' : '>')) ++fmt;
        const bool valid = std::strcmp(dtype_name, "float64") == 0
            ? *fmt == 'd' : (*fmt == 'i' || *fmt == 'l' || *fmt == 'q' || *fmt == 'n');
        if (view_.itemsize != itemsize || !valid || fmt[1]) {
            throw std::runtime_error(std::string(name_) + " must have dtype " + dtype_name);
        }
    }

    template <typename T>
    const T* data() const {
        // NumPy can expose C-contiguous data starting at any byte offset.
        // Preserve the zero-copy path unless typed loads would be unaligned.
        if (view_.len && reinterpret_cast<std::uintptr_t>(view_.buf) % alignof(T)) {
            if (!aligned_) {
                aligned_.reset(new unsigned char[view_.len]);
                std::memcpy(aligned_.get(), view_.buf, view_.len);
            }
            return reinterpret_cast<const T*>(aligned_.get());
        }
        return static_cast<const T*>(view_.buf);
    }

private:
    Py_buffer view_{};
    mutable std::unique_ptr<unsigned char[]> aligned_;
    const char* name_;
    bool active_ = false;
};

class GilRelease {
public:
    GilRelease() : state_(PyEval_SaveThread()) {}
    ~GilRelease() {
        PyEval_RestoreThread(state_);
    }

    GilRelease(const GilRelease&) = delete;
    GilRelease& operator=(const GilRelease&) = delete;

private:
    PyThreadState* state_;
};

void require_2d_shape(const BufferView& buffer, Py_ssize_t cols, const char* name) {
    if (buffer.ndim() != 2 || buffer.dim(1) != cols) {
        throw std::runtime_error(std::string(name) + " must have shape (N, " + std::to_string(cols) + ")");
    }
}

bool read_bool_sequence(PyObject* obj, int index) {
    PyObject* item = PySequence_GetItem(obj, index);
    if (item == nullptr) {
        throw std::runtime_error("pbc must have length 3");
    }
    const int truth = PyObject_IsTrue(item);
    Py_DECREF(item);
    if (truth < 0) {
        throw std::runtime_error("pbc values must be truthy/falsy");
    }
    return truth != 0;
}

struct ObjectDeleter {
    void operator()(PyObject* obj) const { Py_XDECREF(obj); }
};
using Handle = std::unique_ptr<PyObject, ObjectDeleter>;

Handle checked(PyObject* value) {
    if (!value) throw std::runtime_error("could not allocate native neighbor buffers");
    return Handle(value);
}

template<typename T>
T* allocate(PyObject* tuple, Py_ssize_t index, std::size_t count, bool enabled = true) {
    if (!enabled) {
        Py_INCREF(Py_None);
        PyTuple_SET_ITEM(tuple, index, Py_None);
        return nullptr;
    }
    if (count > PY_SSIZE_T_MAX / sizeof(T)) throw std::overflow_error("neighbor output too large");
    auto data = checked(PyByteArray_FromStringAndSize(nullptr, Py_ssize_t(count * sizeof(T))));
    auto* ptr = reinterpret_cast<T*>(PyByteArray_AS_STRING(data.get()));
    PyTuple_SET_ITEM(tuple, index, data.release());
    return ptr;
}

Request parse_request(PyObject* obj) {
    Request req{};
    int direct, group, csr, distances, fp32, coincident = 0, strict = 0;
    if (!PyTuple_Check(obj) ||
        !PyArg_ParseTuple(obj, "dpppipp|pip", &req.cutoff, &direct, &group, &csr, &req.cap,
                          &distances, &fp32, &coincident, &req.capacity, &strict)) {
        throw std::runtime_error("invalid neighbor request tuple");
    }
    req.directed = direct;
    req.group_images = group;
    req.csr = csr;
    req.distances = distances;
    req.float_ranking = fp32;
    req.coincident = coincident;
    req.strict_cutoff = strict;
    if (!std::isfinite(req.cutoff) || req.cutoff <= 0. || !std::isfinite(req.cutoff * req.cutoff)) {
        throw std::runtime_error("cutoff must be a positive finite number");
    }
    if (req.capacity < 0 || req.cap < 0 || (req.cap && !direct) || (direct && group)) {
        throw std::runtime_error("incompatible neighbor request options");
    }
    return req;
}

Mat3 parse_cell(PyObject* obj) {
    if (obj == Py_None) return identity_matrix();
    BufferView buffer(obj, "cell");
    buffer.require_itemsize(sizeof(double), "float64");
    require_2d_shape(buffer, 3, "cell");
    if (buffer.dim(0) != 3) throw std::runtime_error("cell must have shape (3, 3)");
    Mat3 matrix{};
    std::memcpy(matrix.m, buffer.data<double>(), sizeof(matrix.m));
    for (const auto& row : matrix.m) {
        for (double x : row) {
            if (!std::isfinite(x)) throw std::runtime_error("non-finite cell");
        }
    }
    return matrix;
}

int parse_positions(const BufferView& xyz) {
    xyz.require_itemsize(sizeof(double), "float64");
    require_2d_shape(xyz, 3, "positions");
    if (xyz.dim(0) > INT32_MAX) {
        throw std::runtime_error("positions has too many rows for int32 neighbor indices");
    }
    return static_cast<int>(xyz.dim(0));
}

template<class ShiftWord>
Handle build_graph(const Source& src, const Request& req, bool replay, bool return_order) {
    Rows rows = [&]() {
        GilRelease release;
        return Rows(src, req);
    }();
    if (rows.size > INT32_MAX) throw std::overflow_error("more than INT32_MAX neighbor edges");
    const bool groups = req.group_images && (!src.geometry || src.geometry->can_repeat(req.cutoff));
    const auto capacity = std::max(rows.size, std::size_t(req.capacity));
    auto tuple = checked(PyTuple_New(7));
    auto* values = tuple.get();
    Output<ShiftWord> out;
    out.edges = allocate<int32_t>(values, 0, 2 * capacity);
    out.shifts = allocate<ShiftWord>(values, 1, 3 * capacity);
    out.pair_ids = allocate<int32_t>(values, 2, capacity, groups);
    out.unique = allocate<int32_t>(values, 3, 2 * rows.size, groups);
    out.row_ptr = allocate<int64_t>(values, 4, src.n + 1, req.csr);
    out.distances = allocate<double>(values, 5, capacity, req.distances);
    if (replay) {
        out.order = allocate<int64_t>(values, 6, rows.size, return_order && !rows.ptr.empty());
    } else {
        PyTuple_SET_ITEM(values, 6, checked(PyLong_FromSize_t(rows.size)).release());
    }
    std::size_t count = 0;
    {
        GilRelease release;
        out.write(src, req, rows);
        if (groups) count = group_pairs(out.edges, src.n, rows.size, out.pair_ids, out.unique, true);
        // Write directly into the caller's static shape. Only touch the tail
        // here; all valid edges have already been placed by their workers.
        if (capacity > rows.size) {
            std::fill(out.edges + 2 * rows.size, out.edges + 2 * capacity, int32_t(src.n));
            std::fill(out.shifts + 3 * rows.size, out.shifts + 3 * capacity, ShiftWord{0});
            if (groups) std::fill(out.pair_ids + rows.size, out.pair_ids + capacity, 0);
            if (out.distances) std::fill(out.distances + rows.size, out.distances + capacity, 0.);
        }
    }
    if (groups && count < rows.size &&
        PyByteArray_Resize(PyTuple_GET_ITEM(values, 3), Py_ssize_t(2 * count * sizeof(int32_t))) < 0) {
        throw std::runtime_error("cannot resize image groups");
    }
    return tuple;
}

Handle graph_buffers(const Source& src, const Request& req, bool replay = false,
                     bool return_order = false) {
    const bool compact = src.geometry ? src.geometry->compact : src.compact;
    if (compact) return build_graph<int32_t>(src, req, replay, return_order);
    return build_graph<int64_t>(src, req, replay, return_order);
}

Handle legacy_pairs(const Source& src) {
    // The legacy API promises (i, j, shift) order, including equal-distance
    // ties. Partition by center in linear time and sort only within a row.
    // The multi-request API bypasses this compatibility layout entirely.
    auto values = checked(PyTuple_New(6));
    auto* i = allocate<int32_t>(values.get(), 0, src.size);
    auto* j = allocate<int32_t>(values.get(), 1, src.size);
    auto* x = allocate<int64_t>(values.get(), 2, src.size);
    auto* y = allocate<int64_t>(values.get(), 3, src.size);
    auto* z = allocate<int64_t>(values.get(), 4, src.size);
    auto* d = allocate<double>(values.get(), 5, src.size);
    {
        GilRelease release;
        struct Entry {
            int neighbor;
            Shift shift;
            double distance;
        };
        std::vector<std::size_t> ends(src.n);
        src.each([&](std::size_t, int a, int, const Shift&, double) { ++ends[a]; });
        std::size_t count = 0;
        for (auto& value : ends) {
            const auto size = value;
            value = count;
            count += size;
        }
        std::vector<Entry> records(count);
        src.each([&](std::size_t, int a, int b, const Shift& t, double dist) {
            records[ends[a]++] = {b, t, dist};
        });
        auto less = [](const Entry& a, const Entry& b) {
            return std::tie(a.neighbor, a.shift) < std::tie(b.neighbor, b.shift);
        };
        std::size_t k = 0;
        for (std::size_t a = 0; a < ends.size(); ++a) {
            std::sort(records.begin() + k, records.begin() + ends[a], less);
            for (; k < ends[a]; ++k) {
                const auto& pair = records[k];
                i[k] = int(a);
                j[k] = pair.neighbor;
                x[k] = pair.shift[0];
                y[k] = pair.shift[1];
                z[k] = pair.shift[2];
                d[k] = pair.distance;
            }
        }
    }
    auto result = checked(PyDict_New());
    const char* fields[] = {"i", "j", "sx", "sy", "sz", "distance"};
    for (int k = 0; k < 6; ++k) {
        if (PyDict_SetItemString(result.get(), fields[k], PyTuple_GET_ITEM(values.get(), k)) < 0) {
            throw std::runtime_error("cannot create neighbor output");
        }
    }
    return result;
}

PyObject* build(PyObject* xyz_obj, PyObject* cell_obj, PyObject* pbc_obj, int threads,
                const std::vector<Request>& requests,
                PyObject* numbers_obj = nullptr, PyObject* cutoffs_obj = nullptr) {
    BufferView xyz(xyz_obj, "positions");
    const int n = parse_positions(xyz);
    const Mat3 cell = parse_cell(cell_obj);
    bool pbc[3]{};
    if (pbc_obj != Py_None) {
        if (!PySequence_Check(pbc_obj) || PySequence_Size(pbc_obj) != 3) {
            throw std::runtime_error("pbc must be a length-3 sequence");
        }
        for (int k = 0; k < 3; ++k) pbc[k] = read_bool_sequence(pbc_obj, k);
    }
    if (cell_obj == Py_None && (pbc[0] || pbc[1] || pbc[2])) {
        throw std::runtime_error("periodic search requires a cell");
    }
    const bool legacy = numbers_obj != nullptr;
    PairCutoffs species;
    std::unique_ptr<BufferView> numbers, cutoffs;
    if (legacy && numbers_obj != Py_None) {
        numbers = std::make_unique<BufferView>(numbers_obj, "atomic_numbers");
        numbers->require_itemsize(sizeof(int32_t), "int32");
        if (numbers->ndim() != 1 || numbers->dim(0) != n) {
            throw std::runtime_error("atomic_numbers must have shape (N,)");
        }
        species.numbers = numbers->data<int32_t>();
    }
    if (legacy && cutoffs_obj != Py_None) {
        if (!numbers) throw std::runtime_error("pair_cutoffs requires atomic_numbers");
        cutoffs = std::make_unique<BufferView>(cutoffs_obj, "pair_cutoffs");
        cutoffs->require_itemsize(sizeof(double), "float64");
        if (cutoffs->ndim() != 2) throw std::runtime_error("pair_cutoffs must have shape (Z, Z)");
        species.cutoffs = cutoffs->data<double>();
        species.rows = cutoffs->dim(0);
        species.cols = cutoffs->dim(1);
    }
    double cutoff = 0.;
    for (const auto& r : requests) cutoff = std::max(cutoff, r.cutoff);
    auto geometry = [&]() {
        GilRelease release;
        return Geometry(xyz.data<double>(), n, cell, pbc, cutoff);
    }();
    auto result = [&]() {
        GilRelease release;
        return Search(geometry, requests, cutoff, species, threads);
    }();
    Source src{std::size_t(n), xyz.data<double>(), cell, result.sizes.front(), &geometry, &result};
    if (legacy) return legacy_pairs(src).release();
    auto list = checked(PyList_New(Py_ssize_t(requests.size())));
    for (std::size_t k = 0; k < requests.size(); ++k) {
        src.request = k;
        src.size = result.sizes[k];
        PyList_SET_ITEM(list.get(), Py_ssize_t(k), graph_buffers(src, requests[k]).release());
    }
    return list.release();
}

PyObject* translate_error(const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
}

PyObject* py_neighbor_pairs(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *xyz, *cell = Py_None, *pbc = Py_None, *numbers = Py_None, *table = Py_None;
    Request req{};
    req.distances = true;
    int threads = 0;
    static const char* keywords[] = {"positions", "cutoff", "cell", "pbc", "atomic_numbers",
                                     "pair_cutoffs", "num_threads", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "Od|OOOOi", const_cast<char**>(keywords),
                                     &xyz, &req.cutoff, &cell, &pbc, &numbers, &table, &threads)) {
        return nullptr;
    }
    if (!std::isfinite(req.cutoff * req.cutoff) || req.cutoff <= 0.) {
        PyErr_SetString(PyExc_ValueError, "cutoff must be a positive finite number");
        return nullptr;
    }
    try {
        return build(xyz, cell, pbc, threads, {req}, numbers, table);
    } catch (const std::exception& e) {
        return translate_error(e);
    }
}

PyObject* py_neighbor_graphs(PyObject*, PyObject* args) {
    PyObject *xyz, *items, *cell, *pbc;
    int threads;
    if (!PyArg_ParseTuple(args, "OOOOi:neighbor_graphs", &xyz, &items, &cell, &pbc, &threads)) {
        return nullptr;
    }
    try {
        auto seq = checked(PySequence_Fast(items, "requests must be a sequence"));
        const auto count = PySequence_Fast_GET_SIZE(seq.get());
        if (count < 1) throw std::runtime_error("at least one neighbor request is required");
        std::vector<Request> requests;
        requests.reserve(count);
        for (Py_ssize_t k = 0; k < count; ++k) {
            requests.emplace_back(parse_request(PySequence_Fast_GET_ITEM(seq.get(), k)));
        }
        return build(xyz, cell, pbc, threads, requests);
    } catch (const std::exception& e) {
        return translate_error(e);
    }
}

PyObject* py_expand_graph(PyObject*, PyObject* args) {
    PyObject *i_obj, *j_obj, *offsets, *xyz, *cell, *item;
    int return_order = 0;
    if (!PyArg_ParseTuple(args, "OOOOOO|p:expand_graph",
                          &i_obj, &j_obj, &offsets, &xyz, &cell, &item, &return_order)) return nullptr;
    try {
        Request req{};
        int csr, fp32;
        if (!PyTuple_Check(item) || !PyArg_ParseTuple(item, "pip", &csr, &req.cap, &fp32)
            || req.cap < 0) {
            throw std::runtime_error("expected cached edge options (csr, cap, float32_ranking)");
        }
        req.directed = true;
        req.csr = csr;
        req.float_ranking = fp32;
        const auto lattice = parse_cell(cell);
        std::unique_ptr<BufferView> positions;
        int64_t n;
        if (PyLong_Check(xyz)) {
            n = PyLong_AsLongLong(xyz);
            if (n < 0 || n > INT32_MAX || req.cap) {
                throw std::runtime_error("valid positions required for neighbor selection");
            }
        } else {
            positions = std::make_unique<BufferView>(xyz, "positions");
            n = parse_positions(*positions);
        }
        BufferView i(i_obj, "i"), j(j_obj, "j"), t(offsets, "offsets");
        i.require_itemsize(sizeof(int32_t), "int32");
        j.require_itemsize(sizeof(int32_t), "int32");
        t.require_itemsize(sizeof(int64_t), "int64");
        require_2d_shape(t, 3, "offsets");
        if (i.ndim() != 1 || j.ndim() != 1 || i.dim(0) != j.dim(0) || i.dim(0) != t.dim(0)) {
            throw std::runtime_error("inconsistent cached half-pair arrays");
        }
        Source src{std::size_t(n), positions ? positions->data<double>() : nullptr,
                   lattice, std::size_t(i.dim(0))};
        src.i = i.data<int32_t>();
        src.j = j.data<int32_t>();
        src.shifts = t.data<int64_t>();
        {
            GilRelease release;
            for (std::size_t k = 0; k < src.size; ++k) {
                if (src.i[k] < 0 || src.i[k] >= n || src.j[k] < 0 || src.j[k] >= n) {
                    throw std::runtime_error("cached pair references a missing atom");
                }
                for (int axis = 0; axis < 3; ++axis) {
                    const auto shift = src.shifts[3 * k + axis];
                    src.compact &= shift >= -INT32_MAX && shift <= INT32_MAX;
                    if (shift == INT64_MIN) {
                        throw std::overflow_error("cannot reverse cached lattice shift");
                    }
                }
            }
        }
        return graph_buffers(src, req, true, return_order).release();
    } catch (const std::exception& e) {
        return translate_error(e);
    }
}

PyObject* py_group_pairs(PyObject*, PyObject* args) {
    PyObject* edges;
    int n;
    if (!PyArg_ParseTuple(args, "Oi:group_pairs", &edges, &n)) return nullptr;
    try {
        BufferView view(edges, "edges");
        view.require_itemsize(sizeof(int32_t), "int32");
        require_2d_shape(view, 2, "edges");
        const auto count = std::size_t(view.dim(0));
        if (n < 0 || count > INT32_MAX) throw std::runtime_error("invalid pair or atom count");
        auto tuple = checked(PyTuple_New(2));
        auto* ids = allocate<int32_t>(tuple.get(), 0, count);
        auto* unique = allocate<int32_t>(tuple.get(), 1, 2 * count);
        std::size_t size;
        {
            GilRelease release;
            const auto* input = view.data<int32_t>();
            for (std::size_t k = 0; k < 2 * count; ++k) {
                if (input[k] < 0 || input[k] >= n) throw std::runtime_error("pair index out of range");
            }
            size = group_pairs(input, n, count, ids, unique, false);
        }
        if (size < count && PyByteArray_Resize(PyTuple_GET_ITEM(tuple.get(), 1),
                                              Py_ssize_t(2 * size * sizeof(int32_t))) < 0) {
            return nullptr;
        }
        return tuple.release();
    } catch (const std::exception& e) {
        return translate_error(e);
    }
}

#include "csr.h"

PyMethodDef methods[] = {
    {"neighbor_pairs", reinterpret_cast<PyCFunction>(py_neighbor_pairs), METH_VARARGS | METH_KEYWORDS,
     "Find half pairs with integer offsets relative to the input positions."},
    {"neighbor_graphs", py_neighbor_graphs, METH_VARARGS,
     "Emit multiple requested neighbor layouts in one candidate traversal."},
    {"expand_graph", py_expand_graph, METH_VARARGS,
     "Apply a graph layout to cached raw half pairs."},
    {"group_pairs", py_group_pairs, METH_VARARGS, "Group arbitrary oriented pairs in linear time."},
    {"csr_layout", py_csr_layout, METH_VARARGS, "Index arbitrary edge centers in linear time."},
    {"reverse_masks", py_reverse_masks, METH_VARARGS, "Find duplicate edges and missing reverse images."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "_neighbors",
    "Native neighbor search kernels for CURATOR.",
    -1,
    methods,
};

}  // namespace

PyMODINIT_FUNC PyInit__neighbors() {
    return PyModule_Create(&module);
}
