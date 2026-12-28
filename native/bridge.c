// SPDX-License-Identifier: Apache-2.0
#include <Python.h>
#include <stdbool.h>
#include "mesh.h"

// Each call owns its references until the result has crossed back to Python.
// Network and SQLite calls can release the GIL, hence the thread-local frame.
static _Thread_local PyObject *frame;

uint64_t mesh_mark(void) { return PyList_GET_SIZE(frame); }
void mesh_release(uint64_t mark) {
    if (!PyErr_Occurred()) PyList_SetSlice(frame, mark, PyList_GET_SIZE(frame), NULL);
}

static PyObject *keep(PyObject *value) {
    if (!value) return Py_None;
    int ok = PyList_Append(frame, value);
    Py_DECREF(value);
    return ok == 0 ? value : Py_None;
}

PyObject *mesh_call(PyObject *obj, const char *name, PyObject *const *args, size_t n) {
    if (PyErr_Occurred()) return Py_None;
    PyObject *fn = PyObject_GetAttrString(obj, name);
    if (!fn) return Py_None;
    PyObject *result = PyObject_Vectorcall(fn, args, n, NULL);
    Py_DECREF(fn);
    return keep(result);
}
PyObject *mesh_attr(PyObject *obj, const char *name) {
    return PyErr_Occurred() ? Py_None : keep(PyObject_GetAttrString(obj, name));
}
void mesh_set_attr(PyObject *obj, const char *name, PyObject *value) {
    if (!PyErr_Occurred()) PyObject_SetAttrString(obj, name, value);
}
PyObject *mesh_get(PyObject *obj, const char *name) {
    if (PyErr_Occurred()) return Py_None;
    PyObject *value = PyDict_GetItemString(obj, name);
    return value ? keep(Py_NewRef(value)) : Py_None;
}
PyObject *mesh_at(PyObject *obj, uint64_t index) {
    return PyErr_Occurred() ? Py_None : keep(PySequence_GetItem(obj, index));
}
uint64_t mesh_len(PyObject *obj) {
    Py_ssize_t size = PyErr_Occurred() ? 0 : PyObject_Length(obj);
    return size < 0 ? 0 : size;
}
bool mesh_truth(PyObject *obj) { return !PyErr_Occurred() && PyObject_IsTrue(obj) > 0; }
bool mesh_is_none(PyObject *obj) { return obj == Py_None; }
bool mesh_is_dict(PyObject *obj) { return PyDict_Check(obj); }
bool mesh_is_list(PyObject *obj) { return PyList_Check(obj); }
bool mesh_eq(PyObject *obj, const char *value) {
    return !PyErr_Occurred() && PyUnicode_Check(obj) && PyUnicode_CompareWithASCIIString(obj, value) == 0;
}
double mesh_number(PyObject *obj) { return PyErr_Occurred() ? 0 : PyFloat_AsDouble(obj); }
PyObject *mesh_decimal(double n) { return PyErr_Occurred() ? Py_None : keep(PyFloat_FromDouble(n)); }
PyObject *mesh_integer(uint64_t n) { return PyErr_Occurred() ? Py_None : keep(PyLong_FromUnsignedLongLong(n)); }
PyObject *mesh_boolean(bool value) { return value ? Py_True : Py_False; }
PyObject *mesh_none(void) { return Py_None; }
PyObject *mesh_string(const char *value) { return PyErr_Occurred() ? Py_None : keep(PyUnicode_FromString(value)); }
PyObject *mesh_list(void) { return PyErr_Occurred() ? Py_None : keep(PyList_New(0)); }
PyObject *mesh_dict(void) { return PyErr_Occurred() ? Py_None : keep(PyDict_New()); }
void mesh_put(PyObject *obj, PyObject *key, PyObject *value) {
    if (!PyErr_Occurred()) PyDict_SetItem(obj, key, value);
}
void mesh_append(PyObject *obj, PyObject *value) {
    if (!PyErr_Occurred()) PyList_Append(obj, value);
}

static PyObject *invoke(PyObject *self, PyObject *args) {
    PyObject *host, *body = NULL;
    if (!PyArg_ParseTuple(args, "O|O", &host, &body)) return NULL;
    PyObject *refs = PyList_New(0);
    if (!refs) return NULL;
    PyObject *outer = frame;
    frame = refs;
    mesh_Py *result = body ? mesh_chat((mesh_Py *)host, (mesh_Py *)body)
                           : mesh_health((mesh_Py *)host);
    int trap = blood_last_trap_code();
    frame = outer;
    if (trap && !PyErr_Occurred()) PyErr_Format(PyExc_RuntimeError, "Blood trap %d", trap);
    PyObject *reply = PyErr_Occurred() ? NULL : Py_NewRef((PyObject *)result);
    Py_DECREF(refs);
    return reply;
}

static PyMethodDef methods[] = {{"invoke", invoke, METH_VARARGS, NULL}, {NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_mesh", NULL, -1, methods};
PyMODINIT_FUNC PyInit__mesh(void) { return PyModule_Create(&module); }
