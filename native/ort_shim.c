/* The thin part between Blood and ONNX Runtime, whose C API is one large table of functions.
 * The library is opened when a model is, so slash also runs where it is not installed. A model does not
 * change once it is open, so several threads may use it. */
#define _DEFAULT_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <onnxruntime/onnxruntime_c_api.h>

typedef struct {
    const OrtApi *api;
    OrtEnv *env;
    OrtSession *session;
    OrtMemoryInfo *memory;
    OrtAllocator *allocator;
    char *input_name;
    char *output_names[2];
    size_t outputs;
} Model;

/* What a run gave: the boxes and, for a segmentation model, what its masks are mixed from. */
typedef struct {
    OrtValue *values[2];
} Result;

static void say(char *err, size_t cap, const char *text) {
    if (cap) snprintf(err, cap, "%s", text);
}

/* 1 when `status` is an error, whose text goes to `err`. */
static int failed(const OrtApi *api, OrtStatus *status, char *err, size_t cap) {
    if (!status) return 0;
    say(err, cap, api->GetErrorMessage(status));
    api->ReleaseStatus(status);
    return 1;
}

void slash_ort_close(uint64_t handle) {
    Model *m = (Model *)(uintptr_t)handle;
    if (!m) return;
    if (m->input_name) m->allocator->Free(m->allocator, m->input_name);
    for (int i = 0; i < 2; i++)
        if (m->output_names[i]) m->allocator->Free(m->allocator, m->output_names[i]);
    if (m->memory) m->api->ReleaseMemoryInfo(m->memory);
    if (m->session) m->api->ReleaseSession(m->session);
    if (m->env) m->api->ReleaseEnv(m->env);
    free(m);
}

/* Returns 0 on failure. `path` does not end in NUL. */
uint64_t slash_ort_open(const uint8_t *path, size_t path_len, int32_t cuda, int32_t threads, uint8_t *err_bytes, size_t cap) {
    char *err = (char *)err_bytes;
    void *lib = dlopen("libonnxruntime.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return say(err, cap, "ONNX Runtime (libonnxruntime.so.1) is not installed"), 0;
    const OrtApiBase *(*base)(void) = (const OrtApiBase *(*)(void))dlsym(lib, "OrtGetApiBase");
    const OrtApi *api = base ? base()->GetApi(ORT_API_VERSION) : NULL;
    if (!api) return say(err, cap, "ONNX Runtime is older than the one slash was built with"), 0;

    if (threads < 1) {
        /* one per core makes fast cores wait for slow ones, ultralytics stops at 8 as well */
        long cores = sysconf(_SC_NPROCESSORS_ONLN);
        threads = cores < 1 ? 1 : cores > 8 ? 8 : (int32_t)cores;
    }
    Model *m = calloc(1, sizeof *m);
    char *name = malloc(path_len + 1);
    OrtSessionOptions *options = NULL;
    if (!m || !name) return free(m), free(name), say(err, cap, "out of memory"), 0;
    memcpy(name, path, path_len);
    name[path_len] = 0;
    m->api = api;

    int bad = failed(api, api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "slash", &m->env), err, cap) ||
              failed(api, api->CreateSessionOptions(&options), err, cap) ||
              failed(api, api->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL), err, cap) ||
              failed(api, api->SetIntraOpNumThreads(options, threads), err, cap);
    if (!bad && cuda) {
        OrtCUDAProviderOptionsV2 *gpu = NULL;
        /* the default search times every convolution again for each new input size */
        const char *key = "cudnn_conv_algo_search", *value = "HEURISTIC";
        bad = failed(api, api->CreateCUDAProviderOptions(&gpu), err, cap) ||
              failed(api, api->UpdateCUDAProviderOptions(gpu, &key, &value, 1), err, cap) ||
              failed(api, api->SessionOptionsAppendExecutionProvider_CUDA_V2(options, gpu), err, cap);
        if (gpu) api->ReleaseCUDAProviderOptions(gpu);
    }
    size_t inputs = 0;
    bad = bad || failed(api, api->CreateSession(m->env, name, options, &m->session), err, cap) ||
          failed(api, api->GetAllocatorWithDefaultOptions(&m->allocator), err, cap) ||
          failed(api, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &m->memory), err, cap) ||
          failed(api, api->SessionGetInputCount(m->session, &inputs), err, cap) ||
          failed(api, api->SessionGetOutputCount(m->session, &m->outputs), err, cap);
    if (!bad && (inputs != 1 || m->outputs < 1)) say(err, cap, "expected a model with one input"), bad = 1;
    bad = bad || failed(api, api->SessionGetInputName(m->session, 0, m->allocator, &m->input_name), err, cap) ||
          failed(api, api->SessionGetOutputName(m->session, 0, m->allocator, &m->output_names[0]), err, cap) ||
          (m->outputs > 1 && failed(api, api->SessionGetOutputName(m->session, 1, m->allocator, &m->output_names[1]), err, cap));
    if (options) api->ReleaseSessionOptions(options);
    free(name);
    if (bad) return slash_ort_close((uint64_t)(uintptr_t)m), 0;
    return (uint64_t)(uintptr_t)m;
}

/* The four input dimensions, below 1 where the model takes any size. 0 when it is no float image. */
int32_t slash_ort_input_shape(uint64_t handle, int64_t *dims, size_t n) {
    Model *m = (Model *)(uintptr_t)handle;
    const OrtTensorTypeAndShapeInfo *info = NULL;
    OrtTypeInfo *type = NULL;
    ONNXTensorElementDataType element = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    size_t rank = 0;
    char none[1];
    int ok = !failed(m->api, m->api->SessionGetInputTypeInfo(m->session, 0, &type), none, 0) &&
             !failed(m->api, m->api->CastTypeInfoToTensorInfo(type, &info), none, 0) && info &&
             !failed(m->api, m->api->GetTensorElementType(info, &element), none, 0) &&
             element == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
             !failed(m->api, m->api->GetDimensionsCount(info, &rank), none, 0) && rank == 4 && n == 4 &&
             !failed(m->api, m->api->GetDimensions(info, dims, 4), none, 0);
    if (type) m->api->ReleaseTypeInfo(type);
    return ok;
}

/* Copies a metadata value, returns its length or -1 when the model has none or it does not fit. */
int64_t slash_ort_metadata(uint64_t handle, const uint8_t *key, size_t key_len, uint8_t *out, size_t cap) {
    Model *m = (Model *)(uintptr_t)handle;
    OrtModelMetadata *meta = NULL;
    char name[64], none[1], *value = NULL;
    int64_t len = -1;
    if (key_len >= sizeof name) return -1;
    memcpy(name, key, key_len);
    name[key_len] = 0;
    if (failed(m->api, m->api->SessionGetModelMetadata(m->session, &meta), none, 0)) return -1;
    if (!failed(m->api, m->api->ModelMetadataLookupCustomMetadataMap(meta, m->allocator, name, &value), none, 0) && value) {
        size_t n = strlen(value);
        if (n <= cap) memcpy(out, value, n), len = (int64_t)n;
        m->allocator->Free(m->allocator, value);
    }
    m->api->ReleaseModelMetadata(meta);
    return len;
}

static void release(const OrtApi *api, Result *r) {
    for (int i = 0; i < 2; i++)
        if (r->values[i]) api->ReleaseValue(r->values[i]);
    free(r);
}

/* Writes the `rank` dimensions of a float output. */
static int shape_of(const OrtApi *api, OrtValue *value, int64_t *dims, size_t rank, char *err, size_t cap) {
    OrtTensorTypeAndShapeInfo *info = NULL;
    ONNXTensorElementDataType element = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    size_t got = 0;
    int bad = failed(api, api->GetTensorTypeAndShape(value, &info), err, cap) ||
              failed(api, api->GetTensorElementType(info, &element), err, cap) ||
              failed(api, api->GetDimensionsCount(info, &got), err, cap);
    if (!bad && (got != rank || element != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT))
        say(err, cap, "the output is not one of a YOLO model"), bad = 1;
    bad = bad || failed(api, api->GetDimensions(info, dims, rank), err, cap);
    if (info) api->ReleaseTensorTypeAndShapeInfo(info);
    return !bad;
}

/* Runs the model. `out_dims` takes the 3 dimensions of the first output and, when it has room for 7,
 * the 4 of the second. Returns the result, which slash_ort_output takes back, or 0 on failure. */
uint64_t slash_ort_run(uint64_t handle, const float *input, size_t len, const int64_t *dims, size_t rank, int64_t *out_dims,
                       size_t out_rank, uint8_t *err_bytes, size_t cap) {
    Model *m = (Model *)(uintptr_t)handle;
    char *err = (char *)err_bytes;
    size_t wanted = out_rank == 7 ? 2 : 1;
    if (out_rank < 3 || wanted > m->outputs) return say(err, cap, "the model has no output for masks"), 0;
    Result *r = calloc(1, sizeof *r);
    OrtValue *value = NULL;
    if (!r) return say(err, cap, "out of memory"), 0;
    /* ONNX Runtime does not write to an input */
    if (failed(m->api, m->api->CreateTensorWithDataAsOrtValue(m->memory, (void *)input, len * sizeof(float), dims, rank,
                                                              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &value), err, cap))
        return free(r), 0;
    const char *in_name = m->input_name;
    int ok = !failed(m->api, m->api->Run(m->session, NULL, &in_name, (const OrtValue *const *)&value, 1,
                                         (const char *const *)m->output_names, wanted, r->values), err, cap);
    m->api->ReleaseValue(value);
    ok = ok && shape_of(m->api, r->values[0], out_dims, 3, err, cap) &&
         (wanted < 2 || shape_of(m->api, r->values[1], out_dims + 3, 4, err, cap));
    if (!ok) return release(m->api, r), 0;
    return (uint64_t)(uintptr_t)r;
}

/* Copies the outputs and frees them, returns 1 when they have exactly `len` and `mask_len` values. */
int32_t slash_ort_output(uint64_t handle, uint64_t result, float *out, size_t len, float *masks, size_t mask_len) {
    Model *m = (Model *)(uintptr_t)handle;
    Result *r = (Result *)(uintptr_t)result;
    float *to[2] = {out, masks};
    size_t lens[2] = {len, mask_len};
    char none[1];
    int ok = 1;
    for (int i = 0; i < 2 && ok && r->values[i]; i++) {
        OrtTensorTypeAndShapeInfo *info = NULL;
        size_t count = 0;
        void *data = NULL;
        ok = !failed(m->api, m->api->GetTensorTypeAndShape(r->values[i], &info), none, 0) &&
             !failed(m->api, m->api->GetTensorShapeElementCount(info, &count), none, 0) && count == lens[i] &&
             !failed(m->api, m->api->GetTensorMutableData(r->values[i], &data), none, 0);
        if (info) m->api->ReleaseTensorTypeAndShapeInfo(info);
        if (ok) memcpy(to[i], data, lens[i] * sizeof(float));
    }
    release(m->api, r);
    return ok;
}
