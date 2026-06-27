/*
 * test_json.c - unit tests for the JSON library.
 * Part of the ansi-ollama port.
 */
#include "../src/json.h"
#include "../src/buf.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
static int checks   = 0;

#define CHECK(cond, msg)                                                  \
    do {                                                                  \
        checks++;                                                         \
        if (!(cond)) {                                                    \
            failures++;                                                   \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        }                                                                 \
    } while (0)

static void test_roundtrip(void)
{
    const char *src =
        "{\"model\":\"llama3.2\",\"stream\":true,\"options\":"
        "{\"temperature\":0.7,\"num_ctx\":4096},\"messages\":"
        "[{\"role\":\"user\",\"content\":\"hi\"}],\"keep\":null,\"n\":-12}";
    const char *err = NULL;
    JsonValue  *v   = json_parse(src, &err);
    char       *out;

    CHECK(v != NULL, "parse object");
    if (v == NULL) { fprintf(stderr, "  err=%s\n", err); return; }

    CHECK(strcmp(json_get_string(v, "model", "?"), "llama3.2") == 0, "model field");
    CHECK(json_get_bool(v, "stream", 0) == 1, "stream true");
    CHECK(json_get_int(v, "n", 0) == -12, "negative int");
    CHECK(json_object_get(v, "keep")->type == JSON_NULL, "null field");

    {
        JsonValue *opts = json_object_get(v, "options");
        CHECK(json_get_number(opts, "temperature", 0) == 0.7, "nested number");
        CHECK(json_get_int(opts, "num_ctx", 0) == 4096, "nested int");
    }
    {
        JsonValue *msgs = json_object_get(v, "messages");
        JsonValue *m0;
        CHECK(json_array_len(msgs) == 1, "messages length");
        m0 = json_array_get(msgs, 0);
        CHECK(strcmp(json_get_string(m0, "role", "?"), "user") == 0, "message role");
    }

    out = json_dump(v, 0);
    CHECK(out != NULL, "dump");
    if (out != NULL) {
        /* re-parse the dump to confirm it's valid and stable */
        JsonValue *v2 = json_parse(out, &err);
        CHECK(v2 != NULL, "re-parse dump");
        if (v2 != NULL) {
            CHECK(strcmp(json_get_string(v2, "model", "?"), "llama3.2") == 0,
                  "stable model after redump");
            json_free(v2);
        }
        free(out);
    }
    json_free(v);
}

static void test_escapes(void)
{
    const char *src = "\"tab\\tnl\\nquote\\\"unicode\\u00e9end\"";
    const char *err = NULL;
    JsonValue  *v   = json_parse(src, &err);
    char       *out;

    CHECK(v != NULL && v->type == JSON_STRING, "parse escaped string");
    if (v == NULL) return;
    CHECK(strcmp(v->u.string, "tab\tnl\nquote\"unicode\xc3\xa9""end") == 0,
          "decoded escapes incl. UTF-8 \\u00e9");

    out = json_dump(v, 0);
    CHECK(out != NULL && strstr(out, "\\t") != NULL, "re-escapes tab on dump");
    free(out);
    json_free(v);
}

static void test_build(void)
{
    JsonValue *root = json_object();
    JsonValue *arr  = json_array();
    char      *out;

    json_array_append(arr, json_string("a"));
    json_array_append(arr, json_number(42));
    json_object_set(root, "name", json_string("ansi-ollama"));
    json_object_set(root, "items", arr);
    json_object_set(root, "ok", json_bool(1));
    /* overwrite test */
    json_object_set(root, "ok", json_bool(0));

    out = json_dump(root, 0);
    CHECK(out != NULL, "build dump");
    CHECK(out && strcmp(out,
        "{\"name\":\"ansi-ollama\",\"items\":[\"a\",42],\"ok\":false}") == 0,
        "built object serializes exactly");
    if (out && strcmp(out,
        "{\"name\":\"ansi-ollama\",\"items\":[\"a\",42],\"ok\":false}") != 0)
        fprintf(stderr, "  got: %s\n", out);
    free(out);
    json_free(root);
}

static void test_errors(void)
{
    const char *err = NULL;
    CHECK(json_parse("{bad}", &err) == NULL, "reject bad object");
    CHECK(json_parse("[1,2,", &err) == NULL, "reject unterminated array");
    CHECK(json_parse("123 456", &err) == NULL, "reject trailing tokens");
    CHECK(json_parse("\"unterminated", &err) == NULL, "reject unterminated string");
    CHECK(json_parse("nul", &err) == NULL, "reject bad literal");
}

int main(void)
{
    test_roundtrip();
    test_escapes();
    test_build();
    test_errors();

    printf("%d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
