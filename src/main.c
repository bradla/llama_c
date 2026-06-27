/*
 * main.c - entry point and top-level command dispatch for ansi-ollama.
 *
 * Mirrors Ollama's cmd/ : `ollama serve` runs the HTTP API server; other
 * subcommands act as a client against a running server. This file currently
 * implements `serve` (with a few read-only endpoints) and `--version`;
 * remaining subcommands arrive in Phase 5.
 *
 * Part of the ansi-ollama port. C99 + POSIX.
 */
#include "http.h"
#include "json.h"
#include "gguf.h"
#include "llama.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define OLLAMA_VERSION "0.1.0-ansi"

/* Default bind/connect target, matching Ollama's 127.0.0.1:11434. */
static const char *DEFAULT_HOST = "127.0.0.1";
static const int   DEFAULT_PORT = 11434;

/* The single model loaded at `ollama serve <model.gguf>`, shared by handlers.
 * http_serve is single-threaded (one request at a time), so the model's scratch
 * buffers and KV cache are reused safely between requests. */
static LlamaModel *g_model      = NULL;
static const char *g_model_name = "local";

/* defined below; shared by the CLI `run` path and the REST handlers */
static int generate(LlamaModel *m, const char *prompt, int max_new,
                    float temperature, FILE *fp, Buf *out);

/* ------------------------------------------------------------------ */
/* server routing                                                      */
/* ------------------------------------------------------------------ */

static int path_is(const HttpRequest *req, const char *method, const char *path)
{
    return strcmp(req->method, method) == 0 && strcmp(req->path, path) == 0;
}

static void send_json_owned(HttpResponse *res, int status, JsonValue *v)
{
    char *s = json_dump(v, 0);
    if (s != NULL) {
        http_response_json(res, status, s);
        free(s);
    } else {
        http_response_text(res, 500, "out of memory");
    }
    json_free(v);
}

/* GET /api/version -> {"version":"..."} */
static void handle_version(HttpResponse *res)
{
    JsonValue *o = json_object();
    json_object_set(o, "version", json_string(OLLAMA_VERSION));
    send_json_owned(res, 200, o);
}

/* Build one model-list entry describing the loaded model, in the shape Ollama's
 * /api/tags and /api/ps return. */
/* Total parameter count across all tensors, formatted like "1.1B" / "350M". */
static void param_size_str(const Gguf *g, char *out, size_t cap)
{
    uint64_t total = 0;
    size_t   i;
    uint32_t d;
    for (i = 0; i < g->tensor_len; i++) {
        uint64_t n = 1;
        for (d = 0; d < g->tensors[i].n_dims; d++)
            n *= g->tensors[i].dims[d];
        total += n;
    }
    if (total >= 1000000000ULL)
        snprintf(out, cap, "%.1fB", total / 1e9);
    else
        snprintf(out, cap, "%.0fM", total / 1e6);
}

static JsonValue *model_entry(void)
{
    JsonValue *mdl = json_object();
    JsonValue *det = json_object();
    const char *arch = gguf_str(&g_model->gguf, "general.architecture", "llama");
    char        params[32];
    param_size_str(&g_model->gguf, params, sizeof(params));
    json_object_set(mdl, "name",  json_string(g_model_name));
    json_object_set(mdl, "model", json_string(g_model_name));
    json_object_set(mdl, "size",  json_number((double)g_model->gguf.map_size));
    json_object_set(det, "family",         json_string(arch));
    json_object_set(det, "parameter_size", json_string(params));
    json_object_set(det, "quantization_level",
        json_string(gguf_type_name(g_model->token_embd->type)));
    json_object_set(mdl, "details", det);
    return mdl;
}

/* GET /api/tags -> {"models":[...]}  (models available locally) */
static void handle_tags(HttpResponse *res)
{
    JsonValue *o   = json_object();
    JsonValue *arr = json_array();
    if (g_model != NULL)
        json_array_append(arr, model_entry());
    json_object_set(o, "models", arr);
    send_json_owned(res, 200, o);
}

/* GET /api/ps -> {"models":[...]}  (models currently loaded in memory) */
static void handle_ps(HttpResponse *res)
{
    JsonValue *o   = json_object();
    JsonValue *arr = json_array();
    if (g_model != NULL) {
        JsonValue *e = model_entry();
        /* a loaded model also reports how much memory it occupies */
        json_object_set(e, "size_vram", json_number(0)); /* CPU-only: no VRAM */
        json_array_append(arr, e);
    }
    json_object_set(o, "models", arr);
    send_json_owned(res, 200, o);
}

/* POST /api/generate  {model, prompt, stream, options:{num_predict,temperature}}
 * -> {model, response, done:true, ...}  (non-streaming) */
static void handle_generate(const HttpRequest *req, HttpResponse *res)
{
    const char *perr = NULL;
    JsonValue  *body, *opts, *resp;
    const char *prompt;
    Buf         out;
    int         max_new;
    float       temp;

    if (g_model == NULL) { http_response_json(res, 503, "{\"error\":\"no model loaded\"}"); return; }
    body = json_parse(req->body ? req->body : "", &perr);
    if (body == NULL) { http_response_json(res, 400, "{\"error\":\"bad json\"}"); return; }

    prompt  = json_get_string(body, "prompt", "");
    opts    = json_object_get(body, "options");
    max_new = (int)json_get_int(opts, "num_predict", 256);
    temp    = (float)json_get_number(opts, "temperature", 0.0);
    if (max_new <= 0 || max_new > 2048) max_new = 256;

    buf_init(&out);
    fprintf(stderr, "[generate] %d-char prompt, num_predict=%d temp=%.2f\n",
            (int)strlen(prompt), max_new, temp);
    generate(g_model, prompt, max_new, temp, NULL, &out);

    resp = json_object();
    json_object_set(resp, "model", json_string(g_model_name));
    json_object_set(resp, "response", json_string(buf_cstr(&out)));
    json_object_set(resp, "done", json_bool(1));
    json_object_set(resp, "done_reason", json_string("stop"));
    send_json_owned(res, 200, resp);

    buf_free(&out);
    json_free(body);
}

/* Build a TinyLlama/Zephyr-style chat prompt from a messages array. */
static void build_chat_prompt(JsonValue *messages, Buf *out)
{
    size_t i, n = json_array_len(messages);
    for (i = 0; i < n; i++) {
        JsonValue  *msg  = json_array_get(messages, i);
        const char *role = json_get_string(msg, "role", "user");
        const char *content = json_get_string(msg, "content", "");
        buf_printf(out, "<|%s|>\n%s</s>\n", role, content);
    }
    buf_puts(out, "<|assistant|>\n");
}

/* POST /api/chat  {model, messages:[{role,content}], stream, options}
 * -> {model, message:{role,content}, done:true} */
static void handle_chat(const HttpRequest *req, HttpResponse *res)
{
    const char *perr = NULL;
    JsonValue  *body, *messages, *opts, *resp, *msg;
    Buf         prompt, out;
    int         max_new;
    float       temp;

    if (g_model == NULL) { http_response_json(res, 503, "{\"error\":\"no model loaded\"}"); return; }
    body = json_parse(req->body ? req->body : "", &perr);
    if (body == NULL) { http_response_json(res, 400, "{\"error\":\"bad json\"}"); return; }

    messages = json_object_get(body, "messages");
    opts     = json_object_get(body, "options");
    max_new  = (int)json_get_int(opts, "num_predict", 256);
    temp     = (float)json_get_number(opts, "temperature", 0.0);
    if (max_new <= 0 || max_new > 2048) max_new = 256;

    buf_init(&prompt);
    buf_init(&out);
    build_chat_prompt(messages, &prompt);
    fprintf(stderr, "[chat] %d messages, num_predict=%d\n",
            (int)json_array_len(messages), max_new);
    generate(g_model, buf_cstr(&prompt), max_new, temp, NULL, &out);

    msg = json_object();
    json_object_set(msg, "role", json_string("assistant"));
    json_object_set(msg, "content", json_string(buf_cstr(&out)));
    resp = json_object();
    json_object_set(resp, "model", json_string(g_model_name));
    json_object_set(resp, "message", msg);
    json_object_set(resp, "done", json_bool(1));
    json_object_set(resp, "done_reason", json_string("stop"));
    send_json_owned(res, 200, resp);

    buf_free(&prompt);
    buf_free(&out);
    json_free(body);
}

static void route(const HttpRequest *req, HttpResponse *res, void *ctx)
{
    (void)ctx;
    if (path_is(req, "GET", "/") || path_is(req, "HEAD", "/")) {
        http_response_text(res, 200, "Ollama is running");
        return;
    }
    if (path_is(req, "GET", "/api/version")) { handle_version(res); return; }
    if (path_is(req, "GET", "/api/tags"))    { handle_tags(res);    return; }
    if (path_is(req, "GET", "/api/ps"))      { handle_ps(res);      return; }
    if (path_is(req, "POST", "/api/generate")) { handle_generate(req, res); return; }
    if (path_is(req, "POST", "/api/chat"))     { handle_chat(req, res);     return; }

    {
        JsonValue *o = json_object();
        json_object_set(o, "error", json_string("not implemented"));
        send_json_owned(res, 404, o);
    }
    fprintf(stderr, "ansi-ollama: %s %s -> 404\n", req->method, req->path);
}

static int cmd_serve(const char *model_path)
{
    LlamaModel model;
    if (model_path != NULL) {
        fprintf(stderr, "loading model %s ...\n", model_path);
        if (llama_load(&model, model_path) != 0)
            return 1;
        g_model = &model;
        /* derive a display name from the file's basename */
        {
            const char *slash = strrchr(model_path, '/');
            g_model_name = slash ? slash + 1 : model_path;
        }
        fprintf(stderr, "model ready: %s (dim=%d layers=%d vocab=%d)\n",
                g_model_name, model.cfg.dim, model.cfg.n_layers, model.cfg.vocab_size);
    } else {
        fprintf(stderr, "no model given; /api/generate and /api/chat will 503.\n"
                        "  start with: ollama serve <model.gguf>\n");
    }

    fprintf(stderr, "ansi-ollama %s listening on %s:%d\n",
            OLLAMA_VERSION, DEFAULT_HOST, DEFAULT_PORT);
    if (http_serve(DEFAULT_HOST, DEFAULT_PORT, route, NULL) != 0) {
        fprintf(stderr, "ansi-ollama: failed to start server\n");
        if (g_model != NULL) llama_free(&model);
        return 1;
    }
    if (g_model != NULL) llama_free(&model);
    return 0;
}

/* ------------------------------------------------------------------ */
/* client: ask a running server for its version                        */
/* ------------------------------------------------------------------ */

static int cmd_version(void)
{
    HttpResponse res;
    printf("ollama version is %s (client)\n", OLLAMA_VERSION);
    if (http_client_do(DEFAULT_HOST, DEFAULT_PORT, "GET", "/api/version",
                       NULL, NULL, 0, &res) == 0 && res.status == 200) {
        const char *err = NULL;
        JsonValue  *v = json_parse(buf_cstr(&res.body), &err);
        if (v != NULL) {
            printf("server version is %s\n", json_get_string(v, "version", "?"));
            json_free(v);
        }
    }
    http_response_free(&res);
    return 0;
}

/* Format a byte count like Ollama does (e.g. "1.2 GB"). */
static void human_size(double bytes, char *out, size_t cap)
{
    const char *unit[] = {"B", "KB", "MB", "GB", "TB"};
    int i = 0;
    while (bytes >= 1024.0 && i < 4) { bytes /= 1024.0; i++; }
    snprintf(out, cap, "%.1f %s", bytes, unit[i]);
}

/* Shared client lister for `list` (/api/tags) and `ps` (/api/ps). */
static int list_models(const char *endpoint, const char *title)
{
    HttpResponse res;
    JsonValue   *root, *models;
    const char  *err = NULL;
    size_t       i, n;

    if (http_client_do(DEFAULT_HOST, DEFAULT_PORT, "GET", endpoint,
                       NULL, NULL, 0, &res) != 0) {
        fprintf(stderr, "could not connect to server at %s:%d "
                "(is `ollama serve` running?)\n", DEFAULT_HOST, DEFAULT_PORT);
        http_response_free(&res);
        return 1;
    }
    root = json_parse(buf_cstr(&res.body), &err);
    http_response_free(&res);
    if (root == NULL) { fprintf(stderr, "bad response: %s\n", err ? err : "?"); return 1; }

    models = json_object_get(root, "models");
    n = json_array_len(models);
    printf("%-32s %-10s %-8s %s\n", "NAME", "FAMILY", "PARAMS", title);
    for (i = 0; i < n; i++) {
        JsonValue  *m = json_array_get(models, i);
        JsonValue  *d = json_object_get(m, "details");
        char        sz[32];
        human_size(json_get_number(m, "size", 0), sz, sizeof(sz));
        printf("%-32s %-10s %-8s %s\n",
               json_get_string(m, "name", "?"),
               json_get_string(d, "family", "?"),
               json_get_string(d, "parameter_size", "?"),
               sz);
    }
    if (n == 0)
        printf("(no models)\n");
    json_free(root);
    return 0;
}

static int cmd_list(void) { return list_models("/api/tags", "SIZE"); }
static int cmd_ps(void)   { return list_models("/api/ps",   "SIZE"); }

/* ------------------------------------------------------------------ */
/* gguf inspection (like `gguf-dump`): proves the pure-C parser works   */
/* ------------------------------------------------------------------ */

static void print_kv_value(const Gguf *g, const GgufKV *kv)
{
    switch (kv->type) {
    case GGUF_TYPE_STRING:
        printf("\"%.60s\"%s", kv->str, strlen(kv->str) > 60 ? "..." : "");
        break;
    case GGUF_TYPE_FLOAT32: case GGUF_TYPE_FLOAT64:
        printf("%g", kv->f);
        break;
    case GGUF_TYPE_BOOL:
        printf("%s", kv->u ? "true" : "false");
        break;
    case GGUF_TYPE_ARRAY:
        printf("[%s x %llu]",
               kv->arr_type == GGUF_TYPE_STRING ? "string" :
               kv->arr_type == GGUF_TYPE_FLOAT32 ? "f32" : "num",
               (unsigned long long)kv->arr_len);
        if (kv->arr_type == GGUF_TYPE_STRING && kv->arr_len > 0) {
            const char *s0 = gguf_arr_str(g, kv->key, 0);
            if (s0) printf(" e.g. \"%.20s\"", s0);
        }
        break;
    default:
        printf("%lld", (long long)kv->i);
        break;
    }
}

static int cmd_inspect(const char *path)
{
    Gguf        g;
    const char *err = NULL;
    size_t      i, show;
    uint64_t    total_params = 0;

    if (gguf_open(path, &g, &err) != 0) {
        fprintf(stderr, "inspect: %s: %s\n", path, err ? err : "error");
        return 1;
    }

    printf("== %s ==\n", path);
    printf("GGUF version %u, alignment %llu\n",
           g.version, (unsigned long long)g.alignment);
    printf("%lu metadata keys, %lu tensors\n\n",
           (unsigned long)g.kv_len, (unsigned long)g.tensor_len);

    printf("-- metadata --\n");
    for (i = 0; i < g.kv_len; i++) {
        printf("  %-40s = ", g.kv[i].key);
        print_kv_value(&g, &g.kv[i]);
        printf("\n");
    }

    printf("\n-- tensors (first 12) --\n");
    show = g.tensor_len < 12 ? g.tensor_len : 12;
    for (i = 0; i < show; i++) {
        const GgufTensor *t = &g.tensors[i];
        uint32_t d;
        printf("  %-30s %-5s [", t->name, gguf_type_name(t->type));
        for (d = 0; d < t->n_dims; d++)
            printf("%s%llu", d ? "," : "", (unsigned long long)t->dims[d]);
        printf("]  %llu bytes\n", (unsigned long long)t->nbytes);
    }
    for (i = 0; i < g.tensor_len; i++) {
        const GgufTensor *t = &g.tensors[i];
        uint64_t n = 1; uint32_t d;
        for (d = 0; d < t->n_dims; d++) n *= t->dims[d];
        total_params += n;
    }
    printf("\ntotal parameters: %.2f M\n", total_params / 1e6);

    gguf_close(&g);
    return 0;
}

/* ------------------------------------------------------------------ */
/* shared generation: prefill prompt, decode up to max_new tokens.      */
/* Streams decoded text to `fp` (if non-NULL) and/or appends to `out`.  */
/* Returns the number of tokens generated.                              */
/* ------------------------------------------------------------------ */

static int generate(LlamaModel *m, const char *prompt, int max_new,
                    float temperature, FILE *fp, Buf *out)
{
    int     *toks;
    int      n_prompt, pos, next = 0, prev = -1, generated = 0;
    unsigned rng = 1234567u;

    toks = (int *)malloc(sizeof(int) * m->cfg.seq_len);
    if (toks == NULL) return 0;

    n_prompt = tokenizer_encode(&m->tok, prompt, 1, toks, m->cfg.seq_len);
    if (n_prompt < 1) { free(toks); return 0; }

    for (pos = 0; pos < m->cfg.seq_len - 1; pos++) {
        int    token  = (pos < n_prompt) ? toks[pos] : next;
        float *logits = llama_forward(m, token, pos);
        char   piece[512];

        if (pos < n_prompt - 1)
            continue; /* still ingesting the prompt */

        next = llama_sample(m, logits, temperature, 0.9f, &rng);
        if (next == m->tok.eos_id) break;
        if (generated >= max_new) break;

        tokenizer_decode(&m->tok, prev, next, piece, sizeof(piece));
        if (fp != NULL) { fputs(piece, fp); fflush(fp); }
        if (out != NULL) buf_puts(out, piece);
        prev = next;
        generated++;
    }
    free(toks);
    return generated;
}

/* ------------------------------------------------------------------ */
/* run: CLI test path                                                   */
/* ------------------------------------------------------------------ */

static int cmd_run(const char *path, const char *prompt, int max_new)
{
    LlamaModel m;
    clock_t    t0;
    int        generated;

    fprintf(stderr, "loading %s ...\n", path);
    if (llama_load(&m, path) != 0)
        return 1;
    fprintf(stderr, "model: dim=%d layers=%d heads=%d/%d vocab=%d ctx=%d\n---\n",
            m.cfg.dim, m.cfg.n_layers, m.cfg.n_heads, m.cfg.n_kv_heads,
            m.cfg.vocab_size, m.cfg.seq_len);

    printf("%s", prompt);
    fflush(stdout);
    t0 = clock();
    generated = generate(&m, prompt, max_new, 0.0f, stdout, NULL);
    {
        double secs = (double)(clock() - t0) / CLOCKS_PER_SEC;
        printf("\n---\n%d tokens in %.1fs (%.2f tok/s)\n",
               generated, secs, secs > 0 ? generated / secs : 0.0);
    }
    llama_free(&m);
    return 0;
}

static void usage(void)
{
    fprintf(stderr,
        "Usage: ollama [command]\n\n"
        "Available commands:\n"
        "  serve <model.gguf>          Start the API server with a model loaded\n"
        "  run <model.gguf> <prompt>   Generate text from the CLI\n"
        "  list (ls)                   List models available on the server\n"
        "  ps                          List models currently loaded in memory\n"
        "  inspect <model.gguf>        Dump GGUF metadata and tensors\n"
        "  -v, --version               Show version (and query a running server)\n");
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        usage();
        return 1;
    }
    if (strcmp(argv[1], "serve") == 0)
        return cmd_serve(argc > 2 ? argv[2] : NULL);
    if (strcmp(argv[1], "inspect") == 0) {
        if (argc < 3) { fprintf(stderr, "usage: ollama inspect <model.gguf>\n"); return 1; }
        return cmd_inspect(argv[2]);
    }
    if (strcmp(argv[1], "run") == 0) {
        if (argc < 4) { fprintf(stderr, "usage: ollama run <model.gguf> <prompt> [max_tokens]\n"); return 1; }
        return cmd_run(argv[2], argv[3], argc > 4 ? atoi(argv[4]) : 128);
    }
    if (strcmp(argv[1], "list") == 0 || strcmp(argv[1], "ls") == 0)
        return cmd_list();
    if (strcmp(argv[1], "ps") == 0)
        return cmd_ps();
    if (strcmp(argv[1], "-v") == 0 || strcmp(argv[1], "--version") == 0 ||
        strcmp(argv[1], "version") == 0)
        return cmd_version();

    usage();
    return 1;
}
