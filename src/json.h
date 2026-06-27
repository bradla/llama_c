/*
 * json.h - a small, complete JSON parser and serializer.
 *
 * Hand-rolled stand-in for Go's encoding/json. Supports the full JSON grammar
 * (RFC 8259): objects, arrays, strings with \uXXXX escapes and surrogate
 * pairs, numbers, true/false/null. Serializes compact or pretty-printed.
 *
 * Ownership model: every JsonValue owns its children. json_free() on the root
 * frees the whole tree. Functions that "take ownership" (json_array_append,
 * json_object_set) absorb the passed value; do not free it yourself.
 *
 * Part of the ansi-ollama port. C99, no external dependencies.
 */
#ifndef OLL_JSON_H
#define OLL_JSON_H

#include <stddef.h>

typedef enum {
    JSON_NULL,
    JSON_BOOL,
    JSON_NUMBER,
    JSON_STRING,
    JSON_ARRAY,
    JSON_OBJECT
} JsonType;

typedef struct JsonValue JsonValue;

struct JsonValue {
    JsonType type;
    union {
        int    boolean;        /* JSON_BOOL: 0 or 1 */
        double number;         /* JSON_NUMBER */
        char  *string;         /* JSON_STRING: owned, NUL-terminated, UTF-8 */
        struct {               /* JSON_ARRAY */
            JsonValue **items;
            size_t      len;
            size_t      cap;
        } array;
        struct {               /* JSON_OBJECT (insertion-ordered) */
            char      **keys;  /* owned NUL-terminated strings */
            JsonValue **vals;  /* owned values */
            size_t      len;
            size_t      cap;
        } object;
    } u;
};

/* ---- constructors (all heap-allocate; NULL on OOM) ---- */
JsonValue *json_null(void);
JsonValue *json_bool(int b);
JsonValue *json_number(double n);
JsonValue *json_string(const char *s);          /* copies s */
JsonValue *json_string_n(const char *s, size_t n);
JsonValue *json_array(void);
JsonValue *json_object(void);

/* ---- destruction ---- */
void json_free(JsonValue *v);                   /* recursively frees; NULL ok */

/* ---- array ops ---- */
int        json_array_append(JsonValue *arr, JsonValue *val); /* takes ownership; 0 ok / -1 err */
size_t     json_array_len(const JsonValue *arr);
JsonValue *json_array_get(const JsonValue *arr, size_t i);    /* borrow; NULL if OOB */

/* ---- object ops ---- */
/* Sets key->val. Copies key, takes ownership of val. If key exists, replaces
 * (freeing the old value). Returns 0 on success, -1 on error. */
int        json_object_set(JsonValue *obj, const char *key, JsonValue *val);
JsonValue *json_object_get(const JsonValue *obj, const char *key); /* borrow; NULL if absent */
size_t     json_object_len(const JsonValue *obj);
const char *json_object_key(const JsonValue *obj, size_t i);       /* borrow */
JsonValue *json_object_val(const JsonValue *obj, size_t i);        /* borrow */

/* ---- typed accessors with defaults (tolerant of NULL / wrong type) ---- */
const char *json_as_string(const JsonValue *v, const char *def);
double      json_as_number(const JsonValue *v, double def);
long        json_as_int(const JsonValue *v, long def);
int         json_as_bool(const JsonValue *v, int def);

/* Convenience: fetch object field then coerce. obj may be NULL. */
const char *json_get_string(const JsonValue *obj, const char *key, const char *def);
double      json_get_number(const JsonValue *obj, const char *key, double def);
long        json_get_int(const JsonValue *obj, const char *key, long def);
int         json_get_bool(const JsonValue *obj, const char *key, int def);

/* ---- parse ----
 * Parses a NUL-terminated JSON document. On error returns NULL and, if err is
 * non-NULL, points *err at a static description (do not free). Trailing
 * whitespace is allowed; trailing non-whitespace is an error. */
JsonValue *json_parse(const char *text, const char **err);

/* ---- serialize ----
 * Returns a malloc'd NUL-terminated string (caller frees), or NULL on OOM.
 * pretty != 0 indents with two spaces per level. */
char *json_dump(const JsonValue *v, int pretty);

#endif /* OLL_JSON_H */
