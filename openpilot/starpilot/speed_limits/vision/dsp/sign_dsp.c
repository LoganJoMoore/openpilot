// Keeps the sign finder and the sign reader loaded on the comma's DSP and answers pictures sent through a pipe.
//
// Built by hand against the published interface of the Hexagon NN library (see dsp/README.md) and installed next to it in
// /data/starpilot-sign-dsp. Neither the library nor this program's binary is part of the repository.
//
// usage: sign_dsp finder.hxn reader.hxn
// first answer: "DSP1", then the bytes one finder and one reader answer take (uint32 each)
// request:      uint32 model (0 finder, 1 reader), uint32 pictures, the pictures (height x width x RGB)
// answer:       uint32 pictures, float milliseconds on the DSP, the outputs of each picture one after another
#include <dlfcn.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/prctl.h>
#include <time.h>
#include <unistd.h>
#include "hexagon_nn_domains_stub.c"
#include "hexagon_nn_ops.h"

#define LIBRARY "file:///libhexagon_nn_skel_v65.so?hexagon_nn_domains_skel_handle_invoke&_modver=1.0&_dom=cdsp"
#define MAX_PICTURES 16
#define MAX_OUTPUTS 16

static const int OPS[] = {
  OP_INPUT, OP_Supernode_8x8p32to8, OP_QuantizedAdd_8p8to8, OP_OUTPUT, OP_DepthwiseSupernode_8x8p32to8, OP_QuantizedSigmoid_8,
  OP_QuantizedMul_8x8to8, OP_QuantizedConcat_8, OP_QuantizedSplit_8, OP_QuantizedMaxPool_8, OP_QuantizedAvgPool_8,
  OP_ResizeNearestNeighbor_8, OP_Reshape, OP_Transpose_8, OP_QuantizedMatMul_8x8to32, OP_Requantize_32to8, OP_QuantizedSoftmax_8,
  OP_QuantizedHardSwish_8, OP_Requantize_8to8, OP_QuantizedBatchMatMul_8x8to32};
#define N_OPS (sizeof OPS / sizeof *OPS)

typedef struct {
  hexagon_nn_nn_id id;
  int height, width, picture_bytes;
  int outputs, sizes[MAX_OUTPUTS], answer_bytes;
} Model;

static remote_handle64 dsp = 0;
static pid_t listener = 0;

static void leave(int code) {
  if (listener > 0) kill(listener, SIGKILL);
  _exit(code);
}

#define CHECK(call) do { int r_ = (call); if (r_) { fprintf(stderr, "sign_dsp: %s: %d\n", #call, r_); leave(3); } } while (0)

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static void read_all(int fd, void *to, size_t n) {
  for (char *p = to; n;) {
    ssize_t got = read(fd, p, n);
    if (got <= 0) leave(0);  // the sign process is gone
    p += got; n -= got;
  }
}

static void write_all(int fd, const void *from, size_t n) {
  for (const char *p = from; n;) {
    ssize_t put = write(fd, p, n);
    if (put <= 0) leave(0);
    p += put; n -= put;
  }
}

// The DSP asks this process for the library file. It holds a DSP session of its own, so it cannot share ours.
static void start_listener(void) {
  pid_t parent = getpid();
  listener = fork();
  if (listener) return;
  prctl(PR_SET_PDEATHSIG, SIGKILL);
  if (getppid() != parent) _exit(0);
  close(0);
  void *library = dlopen("libcdsp_default_listener.so", RTLD_NOW | RTLD_GLOBAL);
  int (*run)(int, char **) = library ? dlsym(library, "adsp_default_listener_start") : NULL;
  char *arguments[] = {"listener", NULL};
  if (run) run(1, arguments);
  _exit(1);
}

static void load(const char *path, Model *model) {
  FILE *file = fopen(path, "rb");
  if (!file) leave(4);
  fseek(file, 0, SEEK_END);
  long bytes = ftell(file);
  rewind(file);
  unsigned char *data = malloc(bytes);
  if (!data || fread(data, 1, bytes, file) != (size_t)bytes || memcmp(data, "HXN", 3)) leave(4);
  fclose(file);

  static int dims[4096][MAX_OUTPUTS][5];
  CHECK(hexagon_nn_domains_init(dsp, &model->id));
  unsigned *p = (unsigned *)(data + 12);
  while (*p != 9) {
    unsigned id = p[1];
    if (id >= 4096) leave(4);
    if (*p == 0) {
      CHECK(hexagon_nn_domains_append_const_node(dsp, model->id, id, p[2], p[3], p[4], p[5], (unsigned char *)(p + 7), p[6]));
      p += 7 + p[6] / 4;
      continue;
    }
    unsigned op = p[2], inputs = p[4], outputs = p[5];
    if (op >= N_OPS || outputs > MAX_OUTPUTS) leave(4);
    unsigned *shapes = p + 6 + 2 * inputs;
    hexagon_nn_output out[MAX_OUTPUTS] = {0};
    for (unsigned i = 0; i < outputs; i++) {
      out[i].rank = 4;
      for (int j = 0; j < 4; j++) out[i].max_sizes[j] = dims[id][i][j] = shapes[5 * i + j];
      out[i].elementsize = dims[id][i][4] = shapes[5 * i + 4];
    }
    if (OPS[op] == OP_INPUT) {
      model->height = shapes[1];
      model->width = shapes[2];
      model->picture_bytes = shapes[1] * shapes[2] * shapes[3];
    }
    if (OPS[op] == OP_OUTPUT) {
      if (inputs > MAX_OUTPUTS) leave(4);
      model->outputs = inputs;
      model->answer_bytes = 0;
      for (unsigned i = 0; i < inputs; i++) {
        int *d = dims[p[6 + 2 * i]][p[7 + 2 * i]];
        model->sizes[i] = d[0] * d[1] * d[2] * d[3] * d[4];
        model->answer_bytes += model->sizes[i];
      }
    }
    CHECK(hexagon_nn_domains_append_node(dsp, model->id, id, OPS[op], p[3], (hexagon_nn_input *)(p + 6), inputs, out, outputs));
    p += 6 + 2 * inputs + 5 * outputs;
  }
  CHECK(hexagon_nn_domains_prepare(dsp, model->id));
  free(data);
}

static void run(Model *model, unsigned char *picture, unsigned char *answer) {
  static unsigned char spare[1 << 16];  // the library wants a little room behind short outputs
  hexagon_nn_tensordef in = {1, model->height, model->width, 3, picture, model->picture_bytes, model->picture_bytes, 0};
  hexagon_nn_tensordef out[MAX_OUTPUTS] = {0};
  int at = 0, small = model->answer_bytes < 128;
  for (int i = 0; i < model->outputs; i++) {
    out[i].data = small ? spare : answer + at;
    out[i].dataLen = small ? 128 : model->sizes[i];
    at += model->sizes[i];
  }
  CHECK(hexagon_nn_domains_execute_new(dsp, model->id, &in, 1, out, model->outputs));
  if (small) memcpy(answer, spare, model->answer_bytes);
}

int main(int count, char **arguments) {
  if (count != 3) return 2;
  prctl(PR_SET_PDEATHSIG, SIGKILL);
  int answers = dup(1);
  dup2(2, 1);  // the libraries print to stdout
  start_listener();
  usleep(300000);
  CHECK(hexagon_nn_domains_open(LIBRARY, &dsp));
  CHECK(hexagon_nn_domains_config(dsp));
  hexagon_nn_domains_set_powersave_details(dsp, NN_CORNER_TURBO, NN_DCVS_DISABLE, 100);

  static Model models[2];
  load(arguments[1], &models[0]);
  load(arguments[2], &models[1]);
  int most = 0;
  for (int i = 0; i < 2; i++) most = models[i].picture_bytes > most ? models[i].picture_bytes : most;
  for (int i = 0; i < 2; i++) most = models[i].answer_bytes > most ? models[i].answer_bytes : most;
  unsigned char *pictures = malloc((size_t)most * MAX_PICTURES), *results = malloc((size_t)most * MAX_PICTURES + 128);
  if (!pictures || !results) leave(5);
  for (int i = 0; i < 2; i++) {  // the first run is slower than the rest
    memset(pictures, 114, models[i].picture_bytes);
    run(&models[i], pictures, results);
  }
  unsigned hello[3] = {0, models[0].answer_bytes, models[1].answer_bytes};
  memcpy(hello, "DSP1", 4);
  write_all(answers, hello, sizeof hello);

  for (;;) {
    unsigned request[2];
    read_all(0, request, sizeof request);
    if (request[0] > 1 || request[1] < 1 || request[1] > MAX_PICTURES) leave(6);
    Model *model = &models[request[0]];
    read_all(0, pictures, (size_t)model->picture_bytes * request[1]);
    double began = now_ms();
    for (unsigned i = 0; i < request[1]; i++) run(model, pictures + (size_t)i * model->picture_bytes, results + (size_t)i * model->answer_bytes);
    struct { unsigned pictures; float ms; } head = {request[1], (float)(now_ms() - began)};
    write_all(answers, &head, sizeof head);
    write_all(answers, results, (size_t)model->answer_bytes * request[1]);
  }
}
