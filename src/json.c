/*
 * json.c - JSON parser and serializer implementation.
 * Part of the ansi-ollama port. C99, no external dependencies.
 */
#include "json.h"
#include "buf.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* constructors                                                        */
/* ------------------------------------------------------------------ */

static JsonValue *jv_new(JsonType t)
{
    JsonValue *v = (JsonValue *)calloc(1, sizeof(*v));
    if (v != NULL)
        v->type = t;
    return v;
}

JsonValue *json_null(void)   { return jv_new(JSON_NULL); }

JsonValue *json_bool(int b)
{
    JsonValue *v = jv_new(JSON_BOOL);
    if (v != NULL)
        v->u.boolean = b ? 1 : 0;
    return v;
}

JsonValue *json_number(double n)
{
    JsonValue *v = jv_new(JSON_NUMBER);
    if (v != NULL)
        v->u.number = n;
    return v;
}

JsonValue *json_string_n(const char *s, size_t n)
{
    JsonValue *v = jv_new(JSON_STRING);
    if (v == NULL)
        return NULL;
    v->u.string = (char *)malloc(n + 1);
    if (v->u.string == NULL) {
        free(v);
        return NULL;
    }
    if (n > 0)
        memcpy(v->u.string, s, n);
    v->u.string[n] = '\0';
    return v;
}

JsonValue *json_string(const char *s)
{
    return json_string_n(s, strlen(s));
}

JsonValue *json_array(void)  { return jv_new(JSON_ARRAY); }
JsonValue *json_object(void) { return jv_new(JSON_OBJECT); }

/* ------------------------------------------------------------------ */
/* destruction                                                         */
/* ------------------------------------------------------------------ */

void json_free(JsonValue *v)
{
    size_t i;
    if (v == NULL)
        return;
    switch (v->type) {
    case JSON_STRING:
        free(v->u.string);
        break;
    case JSON_ARRAY:
        for (i = 0; i < v->u.array.len; i++)
            json_free(v->u.array.items[i]);
        free(v->u.array.items);
        break;
    case JSON_OBJECT:
        for (i = 0; i < v->u.object.len; i++) {
            free(v->u.object.keys[i]);
            json_free(v->u.object.vals[i]);
        }
        free(v->u.object.keys);
        free(v->u.object.vals);
        break;
    default:
        break;
    }
    free(v);
}

/* ------------------------------------------------------------------ */
/* array / object ops                                                  */
/* ------------------------------------------------------------------ */

static int grow_ptr_array(void ***arr, size_t *cap, size_t need, size_t elem)
{
    void  *p;
    size_t ncap = (*cap == 0) ? 4 : *cap;
    (void)elem;
    if (need <= *cap)
        return 0;
    while (ncap < need) {
        if (ncap > ((size_t)-1) / 2)
            return -1;
        ncap *= 2;
    }
    p = realloc(*arr, ncap * sizeof(void *));
    if (p == NULL)
        return -1;
    *arr = (void **)p;
    *cap = ncap;
    return 0;
}

int json_array_append(JsonValue *arr, JsonValue *val)
{
    if (arr == NULL || arr->type != JSON_ARRAY || val == NULL)
        return -1;
    if (grow_ptr_array((void ***)&arr->u.array.items, &arr->u.array.cap,
                       arr->u.array.len + 1, sizeof(JsonValue *)) != 0)
        return -1;
    arr->u.array.items[arr->u.array.len++] = val;
    return 0;
}

size_t json_array_len(const JsonValue *arr)
{
    return (arr != NULL && arr->type == JSON_ARRAY) ? arr->u.array.len : 0;
}

JsonValue *json_array_get(const JsonValue *arr, size_t i)
{
    if (arr == NULL || arr->type != JSON_ARRAY || i >= arr->u.array.len)
        return NULL;
    return arr->u.array.items[i];
}

int json_object_set(JsonValue *obj, const char *key, JsonValue *val)
{
    size_t i;
    char  *kdup;

    if (obj == NULL || obj->type != JSON_OBJECT || key == NULL || val == NULL)
        return -1;

    /* replace existing */
    for (i = 0; i < obj->u.object.len; i++) {
        if (strcmp(obj->u.object.keys[i], key) == 0) {
            json_free(obj->u.object.vals[i]);
            obj->u.object.vals[i] = val;
            return 0;
        }
    }

    if (grow_ptr_array((void ***)&obj->u.object.keys, &obj->u.object.cap,
                       obj->u.object.len + 1, sizeof(char *)) != 0)
        return -1;
    /* keys and vals share the same length; grow vals to match the new cap */
    {
        void  *p = realloc(obj->u.object.vals,
                           obj->u.object.cap * sizeof(JsonValue *));
        if (p == NULL)
            return -1;
        obj->u.object.vals = (JsonValue **)p;
    }

    kdup = (char *)malloc(strlen(key) + 1);
    if (kdup == NULL)
        return -1;
    strcpy(kdup, key);

    obj->u.object.keys[obj->u.object.len] = kdup;
    obj->u.object.vals[obj->u.object.len] = val;
    obj->u.object.len++;
    return 0;
}

JsonValue *json_object_get(const JsonValue *obj, const char *key)
{
    size_t i;
    if (obj == NULL || obj->type != JSON_OBJECT || key == NULL)
        return NULL;
    for (i = 0; i < obj->u.object.len; i++)
        if (strcmp(obj->u.object.keys[i], key) == 0)
            return obj->u.object.vals[i];
    return NULL;
}

size_t json_object_len(const JsonValue *obj)
{
    return (obj != NULL && obj->type == JSON_OBJECT) ? obj->u.object.len : 0;
}

const char *json_object_key(const JsonValue *obj, size_t i)
{
    if (obj == NULL || obj->type != JSON_OBJECT || i >= obj->u.object.len)
        return NULL;
    return obj->u.object.keys[i];
}

JsonValue *json_object_val(const JsonValue *obj, size_t i)
{
    if (obj == NULL || obj->type != JSON_OBJECT || i >= obj->u.object.len)
        return NULL;
    return obj->u.object.vals[i];
}

/* ------------------------------------------------------------------ */
/* typed accessors                                                     */
/* ------------------------------------------------------------------ */

const char *json_as_string(const JsonValue *v, const char *def)
{
    return (v != NULL && v->type == JSON_STRING) ? v->u.string : def;
}

double json_as_number(const JsonValue *v, double def)
{
    return (v != NULL && v->type == JSON_NUMBER) ? v->u.number : def;
}

long json_as_int(const JsonValue *v, long def)
{
    return (v != NULL && v->type == JSON_NUMBER) ? (long)v->u.number : def;
}

int json_as_bool(const JsonValue *v, int def)
{
    if (v == NULL)
        return def;
    if (v->type == JSON_BOOL)
        return v->u.boolean;
    if (v->type == JSON_NUMBER)
        return v->u.number != 0.0;
    return def;
}

const char *json_get_string(const JsonValue *obj, const char *key, const char *def)
{
    return json_as_string(json_object_get(obj, key), def);
}

double json_get_number(const JsonValue *obj, const char *key, double def)
{
    return json_as_number(json_object_get(obj, key), def);
}

long json_get_int(const JsonValue *obj, const char *key, long def)
{
    return json_as_int(json_object_get(obj, key), def);
}

int json_get_bool(const JsonValue *obj, const char *key, int def)
{
    return json_as_bool(json_object_get(obj, key), def);
}

/* ------------------------------------------------------------------ */
/* parser                                                              */
/* ------------------------------------------------------------------ */

typedef struct {
    const char *p;     /* current position */
    const char *end;   /* one past last char (the NUL) */
    const char *err;   /* set on failure */
} Parser;

static void skip_ws(Parser *ps)
{
    while (ps->p < ps->end) {
        char c = *ps->p;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r')
            ps->p++;
        else
            break;
    }
}

static JsonValue *parse_value(Parser *ps);

/* Encode a Unicode code point as UTF-8 into buf (up to 4 bytes). */
static void utf8_encode(unsigned long cp, Buf *out)
{
    if (cp <= 0x7F) {
        buf_putc(out, (char)cp);
    } else if (cp <= 0x7FF) {
        buf_putc(out, (char)(0xC0 | (cp >> 6)));
        buf_putc(out, (char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        buf_putc(out, (char)(0xE0 | (cp >> 12)));
        buf_putc(out, (char)(0x80 | ((cp >> 6) & 0x3F)));
        buf_putc(out, (char)(0x80 | (cp & 0x3F)));
    } else {
        buf_putc(out, (char)(0xF0 | (cp >> 18)));
        buf_putc(out, (char)(0x80 | ((cp >> 12) & 0x3F)));
        buf_putc(out, (char)(0x80 | ((cp >> 6) & 0x3F)));
        buf_putc(out, (char)(0x80 | (cp & 0x3F)));
    }
}

static int hex4(const char *s, unsigned *out)
{
    unsigned v = 0;
    int      i;
    for (i = 0; i < 4; i++) {
        char c = s[i];
        v <<= 4;
        if (c >= '0' && c <= '9')      v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
        else return -1;
    }
    *out = v;
    return 0;
}

/* Parse a JSON string literal (ps->p points at the opening quote). Returns a
 * malloc'd decoded UTF-8 string, or NULL on error (ps->err set). */
static char *parse_string_raw(Parser *ps)
{
    Buf out;
    buf_init(&out);

    ps->p++; /* skip opening quote */
    while (ps->p < ps->end) {
        char c = *ps->p;
        if (c == '"') {
            char *s;
            ps->p++;
            s = buf_detach(&out);
            if (s == NULL) {
                /* empty string that never allocated: return a real "" */
                s = (char *)malloc(1);
                if (s == NULL) {
                    ps->err = "out of memory";
                    return NULL;
                }
                s[0] = '\0';
            }
            return s;
        }
        if (c == '\\') {
            ps->p++;
            if (ps->p >= ps->end)
                break;
            switch (*ps->p) {
            case '"':  buf_putc(&out, '"');  break;
            case '\\': buf_putc(&out, '\\'); break;
            case '/':  buf_putc(&out, '/');  break;
            case 'b':  buf_putc(&out, '\b'); break;
            case 'f':  buf_putc(&out, '\f'); break;
            case 'n':  buf_putc(&out, '\n'); break;
            case 'r':  buf_putc(&out, '\r'); break;
            case 't':  buf_putc(&out, '\t'); break;
            case 'u': {
                unsigned cp;
                if (ps->p + 4 >= ps->end || hex4(ps->p + 1, &cp) != 0) {
                    ps->err = "invalid \\u escape";
                    buf_free(&out);
                    return NULL;
                }
                ps->p += 4;
                /* surrogate pair */
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    unsigned lo;
                    if (ps->p + 6 < ps->end && ps->p[1] == '\\' &&
                        ps->p[2] == 'u' && hex4(ps->p + 3, &lo) == 0 &&
                        lo >= 0xDC00 && lo <= 0xDFFF) {
                        unsigned long full =
                            0x10000UL + (((unsigned long)(cp - 0xD800)) << 10) +
                            (lo - 0xDC00);
                        ps->p += 6;
                        utf8_encode(full, &out);
                    } else {
                        utf8_encode(0xFFFD, &out); /* lone surrogate */
                    }
                } else {
                    utf8_encode(cp, &out);
                }
                break;
            }
            default:
                ps->err = "invalid escape";
                buf_free(&out);
                return NULL;
            }
            ps->p++;
        } else {
            buf_putc(&out, c);
            ps->p++;
        }
    }
    ps->err = "unterminated string";
    buf_free(&out);
    return NULL;
}

static JsonValue *parse_string(Parser *ps)
{
    char      *s = parse_string_raw(ps);
    JsonValue *v;
    if (s == NULL)
        return NULL;
    v = jv_new(JSON_STRING);
    if (v == NULL) {
        free(s);
        return NULL;
    }
    v->u.string = s;
    return v;
}

static JsonValue *parse_number(Parser *ps)
{
    const char *start = ps->p;
    char       *endp;
    double      d;

    if (*ps->p == '-')
        ps->p++;
    while (ps->p < ps->end && isdigit((unsigned char)*ps->p)) ps->p++;
    if (ps->p < ps->end && *ps->p == '.') {
        ps->p++;
        while (ps->p < ps->end && isdigit((unsigned char)*ps->p)) ps->p++;
    }
    if (ps->p < ps->end && (*ps->p == 'e' || *ps->p == 'E')) {
        ps->p++;
        if (ps->p < ps->end && (*ps->p == '+' || *ps->p == '-')) ps->p++;
        while (ps->p < ps->end && isdigit((unsigned char)*ps->p)) ps->p++;
    }

    d = strtod(start, &endp);
    if (endp != ps->p) {
        ps->err = "invalid number";
        return NULL;
    }
    return json_number(d);
}

static int match_lit(Parser *ps, const char *lit)
{
    size_t n = strlen(lit);
    if ((size_t)(ps->end - ps->p) >= n && memcmp(ps->p, lit, n) == 0) {
        ps->p += n;
        return 1;
    }
    return 0;
}

static JsonValue *parse_array(Parser *ps)
{
    JsonValue *arr = json_array();
    if (arr == NULL)
        return NULL;
    ps->p++; /* [ */
    skip_ws(ps);
    if (ps->p < ps->end && *ps->p == ']') {
        ps->p++;
        return arr;
    }
    for (;;) {
        JsonValue *el;
        skip_ws(ps);
        el = parse_value(ps);
        if (el == NULL) {
            json_free(arr);
            return NULL;
        }
        if (json_array_append(arr, el) != 0) {
            json_free(el);
            json_free(arr);
            ps->err = "out of memory";
            return NULL;
        }
        skip_ws(ps);
        if (ps->p >= ps->end) {
            ps->err = "unterminated array";
            json_free(arr);
            return NULL;
        }
        if (*ps->p == ',') { ps->p++; continue; }
        if (*ps->p == ']') { ps->p++; break; }
        ps->err = "expected ',' or ']' in array";
        json_free(arr);
        return NULL;
    }
    return arr;
}

static JsonValue *parse_object(Parser *ps)
{
    JsonValue *obj = json_object();
    if (obj == NULL)
        return NULL;
    ps->p++; /* { */
    skip_ws(ps);
    if (ps->p < ps->end && *ps->p == '}') {
        ps->p++;
        return obj;
    }
    for (;;) {
        char      *key;
        JsonValue *val;
        skip_ws(ps);
        if (ps->p >= ps->end || *ps->p != '"') {
            ps->err = "expected string key in object";
            json_free(obj);
            return NULL;
        }
        key = parse_string_raw(ps);
        if (key == NULL) {
            json_free(obj);
            return NULL;
        }
        skip_ws(ps);
        if (ps->p >= ps->end || *ps->p != ':') {
            ps->err = "expected ':' in object";
            free(key);
            json_free(obj);
            return NULL;
        }
        ps->p++;
        skip_ws(ps);
        val = parse_value(ps);
        if (val == NULL) {
            free(key);
            json_free(obj);
            return NULL;
        }
        if (json_object_set(obj, key, val) != 0) {
            free(key);
            json_free(val);
            json_free(obj);
            ps->err = "out of memory";
            return NULL;
        }
        free(key);
        skip_ws(ps);
        if (ps->p >= ps->end) {
            ps->err = "unterminated object";
            json_free(obj);
            return NULL;
        }
        if (*ps->p == ',') { ps->p++; continue; }
        if (*ps->p == '}') { ps->p++; break; }
        ps->err = "expected ',' or '}' in object";
        json_free(obj);
        return NULL;
    }
    return obj;
}

static JsonValue *parse_value(Parser *ps)
{
    skip_ws(ps);
    if (ps->p >= ps->end) {
        ps->err = "unexpected end of input";
        return NULL;
    }
    switch (*ps->p) {
    case '{': return parse_object(ps);
    case '[': return parse_array(ps);
    case '"': return parse_string(ps);
    case 't': if (match_lit(ps, "true"))  return json_bool(1);
              ps->err = "invalid token"; return NULL;
    case 'f': if (match_lit(ps, "false")) return json_bool(0);
              ps->err = "invalid token"; return NULL;
    case 'n': if (match_lit(ps, "null"))  return json_null();
              ps->err = "invalid token"; return NULL;
    default:
        if (*ps->p == '-' || isdigit((unsigned char)*ps->p))
            return parse_number(ps);
        ps->err = "unexpected character";
        return NULL;
    }
}

JsonValue *json_parse(const char *text, const char **err)
{
    Parser     ps;
    JsonValue *v;

    ps.p   = text;
    ps.end = text + strlen(text);
    ps.err = NULL;

    v = parse_value(&ps);
    if (v == NULL) {
        if (err != NULL)
            *err = ps.err ? ps.err : "parse error";
        return NULL;
    }
    skip_ws(&ps);
    if (ps.p != ps.end) {
        if (err != NULL)
            *err = "trailing characters after JSON value";
        json_free(v);
        return NULL;
    }
    return v;
}

/* ------------------------------------------------------------------ */
/* serializer                                                          */
/* ------------------------------------------------------------------ */

static void dump_string(const char *s, Buf *out)
{
    buf_putc(out, '"');
    for (; *s != '\0'; s++) {
        unsigned char c = (unsigned char)*s;
        switch (c) {
        case '"':  buf_puts(out, "\\\""); break;
        case '\\': buf_puts(out, "\\\\"); break;
        case '\b': buf_puts(out, "\\b");  break;
        case '\f': buf_puts(out, "\\f");  break;
        case '\n': buf_puts(out, "\\n");  break;
        case '\r': buf_puts(out, "\\r");  break;
        case '\t': buf_puts(out, "\\t");  break;
        default:
            if (c < 0x20)
                buf_printf(out, "\\u%04x", (unsigned)c);
            else
                buf_putc(out, (char)c); /* pass UTF-8 bytes through */
            break;
        }
    }
    buf_putc(out, '"');
}

static void dump_number(double n, Buf *out)
{
    /* Integers print without a decimal point, like Go's json for whole floats
     * that fit. Otherwise use %.17g for round-trip safety. */
    double r = (double)(long long)n;
    if (r == n && n >= -9.007199254740992e15 && n <= 9.007199254740992e15)
        buf_printf(out, "%lld", (long long)n);
    else
        buf_printf(out, "%.17g", n);
}

static void dump_indent(Buf *out, int depth)
{
    int i;
    buf_putc(out, '\n');
    for (i = 0; i < depth; i++)
        buf_puts(out, "  ");
}

static void dump_value(const JsonValue *v, int pretty, int depth, Buf *out)
{
    size_t i;
    if (v == NULL) {
        buf_puts(out, "null");
        return;
    }
    switch (v->type) {
    case JSON_NULL:   buf_puts(out, "null"); break;
    case JSON_BOOL:   buf_puts(out, v->u.boolean ? "true" : "false"); break;
    case JSON_NUMBER: dump_number(v->u.number, out); break;
    case JSON_STRING: dump_string(v->u.string, out); break;
    case JSON_ARRAY:
        if (v->u.array.len == 0) { buf_puts(out, "[]"); break; }
        buf_putc(out, '[');
        for (i = 0; i < v->u.array.len; i++) {
            if (i > 0) buf_putc(out, ',');
            if (pretty) dump_indent(out, depth + 1);
            dump_value(v->u.array.items[i], pretty, depth + 1, out);
        }
        if (pretty) dump_indent(out, depth);
        buf_putc(out, ']');
        break;
    case JSON_OBJECT:
        if (v->u.object.len == 0) { buf_puts(out, "{}"); break; }
        buf_putc(out, '{');
        for (i = 0; i < v->u.object.len; i++) {
            if (i > 0) buf_putc(out, ',');
            if (pretty) dump_indent(out, depth + 1);
            dump_string(v->u.object.keys[i], out);
            buf_putc(out, ':');
            if (pretty) buf_putc(out, ' ');
            dump_value(v->u.object.vals[i], pretty, depth + 1, out);
        }
        if (pretty) dump_indent(out, depth);
        buf_putc(out, '}');
        break;
    }
}

char *json_dump(const JsonValue *v, int pretty)
{
    Buf out;
    buf_init(&out);
    dump_value(v, pretty, 0, &out);
    if (out.data == NULL)
        return buf_detach(&out); /* propagate OOM as NULL */
    return buf_detach(&out);
}
