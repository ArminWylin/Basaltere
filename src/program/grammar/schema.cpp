// src/program/grammar/schema.cpp - see schema.hpp. The JSON-schema conversion is a port of llama.cpp's
// json-schema-to-grammar (schema_convert.cpp, json_schema.cpp); this file adds the tool-call and request grammars.
#include "basalt/program/grammar/schema.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

#include "schema_internal.hpp"

namespace basalt::program::grammar {

namespace {

using Type = JsonValue::Type;

std::string literal(const std::string& s) { return gbnf_format_literal(s); }

std::string join(const std::vector<std::string>& v, const std::string& sep) {
    std::string o;
    for (size_t i = 0; i < v.size(); ++i) o += (i ? sep : "") + v[i];
    return o;
}

bool read_json(const std::string& text, JsonValue& v, std::string& err) { return JsonReader::parse(text, v, err); }

// Follows local $ref links ("#/a/b") to the schema they name; null if one does not resolve.
const JsonValue* deref(const JsonValue* root, const JsonValue* s) {
    for (int guard = 0; s && s->is(Type::Object) && guard < 32; ++guard) {
        const JsonValue* r = s->get("$ref");
        if (!r || !r->is(Type::String)) break;
        if (r->s.compare(0, 2, "#/") != 0 || !root) return nullptr;
        const JsonValue* cur = root;
        size_t pos = 2;
        while (cur && pos <= r->s.size()) {
            size_t e = r->s.find('/', pos);
            std::string part = r->s.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
            if (cur->is(Type::Object)) {
                cur = cur->get(part);
            } else if (cur->is(Type::Array)) {
                const size_t limit = cur->items.size();
                bool ok_idx = !part.empty() && limit > 0;
                size_t idx = 0;
                for (size_t k = 0; ok_idx && k < part.size(); ++k) {
                    const char ch = part[k];
                    if (ch < '0' || ch > '9') { ok_idx = false; break; }
                    const size_t d = (size_t) (ch - '0');
                    if (idx > ((std::numeric_limits<size_t>::max)() - d) / 10) { ok_idx = false; break; }
                    idx = idx * 10 + d;
                    if (idx >= limit) { ok_idx = false; break; }
                }
                cur = ok_idx ? &cur->items[idx] : nullptr;
            } else {
                cur = nullptr;
            }
            if (e == std::string::npos) break;
            pos = e + 1;
        }
        s = cur;
    }
    if (s && s->is(Type::Object)) {
        if (const JsonValue* r = s->get("$ref"); r && r->is(Type::String)) return nullptr;
    }
    return s;
}

}  // namespace

std::string json_schema_to_gbnf(const std::string& schema_json, std::string& err) {
    JsonValue schema;
    if (!read_json(schema_json, schema, err)) return "";
    try {
        return schema_document_to_gbnf(build_schema_document(schema));
    } catch (const std::invalid_argument& e) {
        err = std::string("schema: ") + e.what();
    } catch (const std::runtime_error& e) {
        err = std::string("schema: JSON schema conversion failed:\n") + e.what();
    }
    return "";
}

// ------------------------------------------------------------------------------------------ tool calls

namespace {

// True when the schema is a type that is raw text in a parameter: "string", or a type list naming "string".
bool is_text_type(const JsonValue& t) {
    if (t.is(Type::String)) return t.s == "string";
    return t.is(Type::Array) && std::any_of(t.items.begin(), t.items.end(),
                                            [](const JsonValue& v) { return v.is(Type::String) && v.s == "string"; });
}

// One branch of an anyOf/oneOf/allOf: a plain string (type "string" or a list of string and null, no enum/const/
// structure) or null. `has_text` is set when it can be text.
bool plain_text_branch(const JsonValue* b, bool& has_text) {
    if (!b || !b->is(Type::Object)) return false;
    for (const char* k : {"enum", "const", "anyOf", "oneOf", "allOf", "properties", "items", "$ref"})
        if (b->get(k)) return false;
    const JsonValue* t = b->get("type");
    if (!t) return false;
    if (t->is(Type::String)) {
        if (t->s == "string") has_text = true;
        return t->s == "string" || t->s == "null";
    }
    if (!t->is(Type::Array)) return false;
    for (const JsonValue& v : t->items) {
        if (!v.is(Type::String) || (v.s != "string" && v.s != "null")) return false;
        if (v.s == "string") has_text = true;
    }
    return true;
}

// One branch of a bare-type union: only `type` (plus title/description), a scalar type name or a list of them with no
// enum/const/structure. `has_text` is set when it can be text. A union of bare types whose branches include "string"
// takes raw text, as the same union written as a type list does (upstream #2301): Qwen4 writes a date raw, and the
// parser json-decodes it back when it is a number. A branch with anything else (enum, items, minimum, ...) stays JSON.
bool bare_scalar_branch(const JsonValue* b, bool& has_text) {
    if (!b || !b->is(Type::Object)) return false;
    for (const auto& m : b->members)
        if (m.first != "type" && m.first != "title" && m.first != "description") return false;
    const JsonValue* t = b->get("type");
    if (!t) return false;
    const auto scalar = [&](const JsonValue& v) {
        if (!v.is(Type::String)) return false;
        const bool ok = v.s == "string" || v.s == "number" || v.s == "integer" || v.s == "boolean" || v.s == "null";
        if (ok && v.s == "string") has_text = true;
        return ok;
    };
    if (t->is(Type::String)) return scalar(*t);
    if (!t->is(Type::Array) || t->items.empty()) return false;
    for (const JsonValue& v : t->items)
        if (!scalar(v)) return false;
    return true;
}

// A parameter written as anyOf/oneOf (or a one-branch allOf) whose every branch is a plain string or null, with at
// least one string: it takes raw text like a string, and `null` is just text it may write.
bool text_union(const JsonValue* ps, const JsonValue* root) {
    if (!ps || !ps->is(Type::Object) || ps->get("type") || ps->get("enum") || ps->get("const") ||
        ps->get("properties") || ps->get("items"))
        return false;
    const JsonValue* u = nullptr;
    for (const char* k : {"anyOf", "oneOf", "allOf"}) {
        if (const JsonValue* v = ps->get(k)) {
            if (u || !v->is(Type::Array) || v->items.empty()) return false;
            if (k[0] == 'a' && k[1] == 'l' && v->items.size() != 1) return false;
            u = v;
        }
    }
    if (!u) return false;
    bool has_text = false;
    for (const JsonValue& b : u->items) {
        const JsonValue* br = deref(root, &b);
        if (!plain_text_branch(br, has_text) && !bare_scalar_branch(br, has_text)) return false;
    }
    return has_text;
}

// A union of finite string literal branches takes the same raw form as an all-string enum (a tool parameter declared as
// anyOf/oneOf of string enums or consts is a closed set of text choices, not a JSON value the encoder would render back
// as raw text: issue #2000).  Empty when the schema is not exactly that, or a choice needs escaping in the raw form.
std::vector<std::string> string_choice_union(const JsonValue& schema) {
    const JsonValue* one = schema.get("oneOf");
    const JsonValue* any = schema.get("anyOf");
    if ((one != nullptr) == (any != nullptr)) return {};
    const JsonValue* branches = one ? one : any;
    if (!branches->is(Type::Array) || branches->items.empty()) return {};
    for (const auto& m : schema.members)
        if (m.first != "oneOf" && m.first != "anyOf" && m.first != "title" && m.first != "description") return {};

    std::set<std::string> seen;
    std::vector<std::string> choices;
    for (const JsonValue& branch : branches->items) {
        if (!branch.is(Type::Object)) return {};
        for (const auto& m : branch.members)
            if (m.first != "type" && m.first != "enum" && m.first != "const" &&
                m.first != "title" && m.first != "description") return {};
        const JsonValue* type = branch.get("type");
        if (type && (!type->is(Type::String) || type->s != "string")) return {};
        const JsonValue* en = branch.get("enum");
        const JsonValue* cn = branch.get("const");
        if ((en != nullptr) == (cn != nullptr) || (en && (!en->is(Type::Array) || en->items.empty()))) return {};
        auto add = [&](const JsonValue& v) {
            // Keep choices that need escaping out of the raw parameter form.
            if (!v.is(Type::String) || v.s.empty() || std::any_of(v.s.begin(), v.s.end(), [](unsigned char c) {
                    return c < ' ' || c == 127 || c == '<';
                })) return false;
            if (!seen.insert(v.s).second) return !one;   // oneOf: a repeated choice is not a closed set
            choices.push_back(literal(v.s));
            return true;
        };
        if (en) {
            for (const JsonValue& v : en->items)
                if (!add(v)) return {};
        } else if (!add(*cn)) {
            return {};
        }
    }
    return choices;
}

std::string hex_escape(unsigned char c) {
    static const char* h = "0123456789abcdef";
    return std::string("\\x") + h[c >> 4] + h[c & 15];
}

// The UTF-8 characters of `s`: a grammar's literals and classes read characters, not bytes.
std::vector<std::string> utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        size_t n = 1;
        while (i + n < s.size() && ((unsigned char) s[i + n] & 0xC0) == 0x80) ++n;
        out.push_back(s.substr(i, n));
        i += n;
    }
    return out;
}

// Text that never contains the closing tag: a KMP automaton over the tag's characters, one rule per matched length.
// The tag's last character is the one move the automaton refuses.
std::string add_free_text(SchemaConverter& c, const std::string& tag) {
    const std::vector<std::string> chars = utf8_chars(tag);
    size_t n = chars.size();
    std::set<std::string> alpha(chars.begin(), chars.end());
    std::string excluded;
    for (const std::string& a : alpha) excluded += a.size() == 1 ? hex_escape((unsigned char) a[0]) : a;
    for (size_t i = 0; i < n; ++i) {
        std::vector<std::string> alts;
        for (const std::string& a : alpha) {
            std::vector<std::string> seen(chars.begin(), chars.begin() + (std::ptrdiff_t) i);
            seen.push_back(a);
            size_t k = (std::min)(seen.size(), n);
            while (k > 0 && !std::equal(chars.begin(), chars.begin() + (std::ptrdiff_t) k, seen.end() - (std::ptrdiff_t) k)) --k;
            if (k == n) continue;
            alts.push_back(literal(a) + " free-text-" + std::to_string(k));
        }
        alts.push_back("[^" + excluded + "] free-text-0");
        alts.push_back("\"\"");
        c.add_rule("free-text-" + std::to_string(i), join(alts, " | "));
    }
    return "free-text-0";
}

// Text that never contains any of `tags`: an Aho-Corasick automaton over the tags' characters, one rule per trie
// node; the move that would complete a tag is the one refused. The text may not end in a state reached by one of
// `no_end`. For the Qwen form the tags are the sequences that really end a value, so a value may hold a literal
// closing tag (an XML file, code that prints the tag), the way the output parser reads it (issue #2031).
std::string add_free_text_any(SchemaConverter& c, const std::vector<std::string>& tags, const std::string& prefix,
                              const std::vector<std::string>& no_end = {}) {
    std::vector<std::map<std::string, int>> go(1);
    std::vector<bool> term(1, false);
    std::set<std::string> alpha;
    for (const std::string& t : tags) {
        int s = 0;
        for (const std::string& ch : utf8_chars(t)) {
            alpha.insert(ch);
            auto it = go[(size_t) s].find(ch);
            if (it == go[(size_t) s].end()) {
                go.emplace_back();
                term.push_back(false);
                const int nxt = (int) go.size() - 1;
                go[(size_t) s][ch] = nxt;
                s = nxt;
            } else {
                s = it->second;
            }
        }
        term[(size_t) s] = true;
    }
    const size_t n = go.size();
    std::vector<int> fail(n, 0);
    std::vector<std::map<std::string, int>> delta(n);
    std::vector<int> order;
    for (const std::string& a : alpha) {
        auto it = go[0].find(a);
        delta[0][a] = it == go[0].end() ? 0 : it->second;
        if (it != go[0].end()) order.push_back(it->second);
    }
    for (size_t qi = 0; qi < order.size(); ++qi) {             // breadth first: a node's failure link is shallower
        const int s = order[qi];
        if (term[(size_t) fail[(size_t) s]]) term[(size_t) s] = true;
        for (const std::string& a : alpha) {
            auto it = go[(size_t) s].find(a);
            if (it != go[(size_t) s].end()) {
                fail[(size_t) it->second] = delta[(size_t) fail[(size_t) s]][a];
                delta[(size_t) s][a] = it->second;
                order.push_back(it->second);
            } else {
                delta[(size_t) s][a] = delta[(size_t) fail[(size_t) s]][a];
            }
        }
    }
    std::string excluded;
    for (const std::string& a : alpha) excluded += a.size() == 1 ? hex_escape((unsigned char) a[0]) : a;
    // the value is always followed by its close, so a text ending in a `no_end` sequence would read the close twice
    std::vector<bool> nonfinal(n, false);
    for (const std::string& t : no_end) {
        int s = 0;
        for (const std::string& ch : utf8_chars(t)) { auto it = delta[(size_t) s].find(ch); s = it == delta[(size_t) s].end() ? 0 : it->second; }
        nonfinal[(size_t) s] = true;
    }
    for (size_t s = 0; s < n; ++s) {
        if (term[s]) continue;
        std::vector<std::string> alts;
        for (const std::string& a : alpha) {
            const int t = delta[s][a];
            if (term[(size_t) t]) continue;
            alts.push_back(literal(a) + " " + prefix + std::to_string(t));
        }
        alts.push_back("[^" + excluded + "] " + prefix + "0");
        if (!nonfinal[s]) alts.push_back("\"\"");
        c.add_rule(prefix + std::to_string(s), join(alts, " | "));
    }
    return prefix + "0";
}

// The free text of a raw parameter value. For a form whose value close sits on its own line and is followed by the
// next parameter or the function's close (the Qwen form), only those two sequences end a value; any other form keeps
// the plain rule (no closing tag anywhere in the value).
std::string free_text_rule(SchemaConverter& c, const ToolForm& form, bool strict = false) {
    const std::string nl_close = "\n" + form.text_end + "\n";
    if (!form.text_end.empty() && form.param_close == nl_close && !form.param_open.empty() && !form.fn_close.empty() && !strict)
        return add_free_text_any(c, {form.param_close + form.param_open, form.param_close + form.fn_close}, "free-text-x-");
    if (!form.text_end.empty() && form.param_close == nl_close && !form.param_open.empty() && !form.fn_close.empty())
        // strict: where required parameters follow, the close on its own line followed by "</" is never text, so the
        // model cannot write a variant of the function close into the value and must go on to the next parameter;
        // the value also may not end in the close itself. Cost: such a value cannot hold a "</parameter>" line
        // followed by a line that starts with "</".
        return add_free_text_any(c, {form.param_close + form.param_open, form.param_close + form.fn_close.substr(0, 2)}, "free-text-s-",
                                 {nl_close.substr(0, nl_close.size() - 1)});
    return strict ? std::string() : add_free_text(c, form.text_end);   // other forms: one plain rule, shared
}

// The object variants of a oneOf/anyOf union, nested unions flattened.
void collect_variants(const JsonValue* root, const JsonValue* s, std::vector<const JsonValue*>& out, int depth) {
    s = deref(root, s);
    if (!s || !s->is(Type::Object) || depth > 8) return;
    bool is_union = false;
    for (const char* k : {"oneOf", "anyOf"}) {
        if (const JsonValue* u = s->get(k); u && u->is(Type::Array)) {
            is_union = true;
            for (const JsonValue& alt : u->items) collect_variants(root, &alt, out, depth + 1);
        }
    }
    const JsonValue* p = s->get("properties");
    if (!is_union && p && p->is(Type::Object)) out.push_back(s);
}

bool string_enum(const JsonValue& s) {
    const JsonValue* e = s.is(Type::Object) ? s.get("enum") : nullptr;
    return e && e->is(Type::Array) &&
           std::all_of(e->items.begin(), e->items.end(), [](const JsonValue& v) { return v.is(Type::String); });
}

JsonValue json_string(const std::string& text) {
    JsonValue v;
    v.type = Type::String;
    v.s = text;
    return v;
}

// Two schemas for one property name in different variants: string enums are united, anything else becomes an anyOf.
JsonValue merge_property(const JsonValue& cur, const JsonValue& add) {
    if (cur.dump() == add.dump()) return cur;
    if (string_enum(cur) && string_enum(add)) {
        JsonValue merged = cur;
        JsonValue en = *cur.get("enum");
        for (const JsonValue& e : add.get("enum")->items) {
            auto same = [&](const JsonValue& x) { return x.s == e.s; };
            if (std::none_of(en.items.begin(), en.items.end(), same)) en.items.push_back(e);
        }
        merged.set("enum", en);
        return merged;
    }
    JsonValue alts;
    alts.type = Type::Array;
    const JsonValue* any = cur.get("anyOf");
    if (any && any->is(Type::Array) && cur.members.size() == 1) alts = *any;
    else alts.items.push_back(cur);
    auto same = [&](const JsonValue& x) { return x.dump() == add.dump(); };
    if (std::none_of(alts.items.begin(), alts.items.end(), same)) alts.items.push_back(add);
    JsonValue merged;
    merged.type = Type::Object;
    merged.set("anyOf", alts);
    return merged;
}

// Parameters sent as a union of objects ({"properties": {}, "oneOf": [...]}, as zod-generated tools do) become one
// object: every property of every variant, and required only what every variant requires (the client still checks
// the variant). False when the parameters are not such a union.
bool flatten_union(const JsonValue* params, JsonValue& out) {
    if (!params || !params->is(Type::Object)) return false;
    if (const JsonValue* p = params->get("properties"); p && p->is(Type::Object) && !p->members.empty()) return false;
    std::vector<const JsonValue*> variants;
    for (const char* k : {"oneOf", "anyOf"}) {
        if (const JsonValue* u = params->get(k); u && u->is(Type::Array))
            for (const JsonValue& alt : u->items) collect_variants(params, &alt, variants, 0);
    }
    if (variants.empty()) return false;

    JsonValue props;
    props.type = Type::Object;
    std::map<std::string, size_t> required_by;   // property -> number of variants that require it
    for (const JsonValue* v : variants) {
        for (const auto& m : v->get("properties")->members) {
            const JsonValue* r = deref(params, &m.second);
            JsonValue value;
            if (r) value = *r;
            else value.type = Type::Object;
            const JsonValue* cur = props.get(m.first);
            props.set(m.first, cur ? merge_property(*cur, value) : value);
        }
        if (const JsonValue* req = v->get("required"); req && req->is(Type::Array)) {
            for (const JsonValue& n : req->items)
                if (n.is(Type::String)) ++required_by[n.s];
        }
    }

    JsonValue required;
    required.type = Type::Array;
    for (const auto& m : props.members) {
        auto it = required_by.find(m.first);
        if (it != required_by.end() && it->second == variants.size()) required.items.push_back(json_string(m.first));
    }
    out = JsonValue();
    out.type = Type::Object;
    out.set("type", json_string("object"));
    out.set("properties", props);
    out.set("required", required);
    for (const char* k : {"$defs", "definitions"})
        if (const JsonValue* d = params->get(k)) out.set(k, *d);
    return true;
}

}  // namespace

namespace {
ToolForm g_tool_form;
}

void set_tool_form(const ToolForm& form) { g_tool_form = form; }
const ToolForm& tool_form() { return g_tool_form; }

std::string tool_call_gbnf(const std::string& tools_json, const ToolGrammarOptions& opt, std::string& err) {
    const ToolForm& form = tool_form();
    if (form.call_open.empty()) {
        err = "tools: this model has no tool-call grammar";
        return "";
    }
    JsonValue tools;
    if (!read_json(tools_json, tools, err)) return "";
    if (!tools.is(Type::Array) || tools.items.empty()) {
        err = "tools: expected a non-empty array";
        return "";
    }
    SchemaConverter c;
    std::string text_rule, text_rule_strict;   // strict: used where more required parameters follow
    std::vector<std::string> fns;
    for (size_t ti = 0; ti < tools.items.size(); ++ti) {
        const JsonValue* tool = &tools.items[ti];
        if (const JsonValue* f = tool->is(Type::Object) ? tool->get("function") : nullptr) tool = f;
        const JsonValue* nm = tool->is(Type::Object) ? tool->get("name") : nullptr;
        if (!nm || !nm->is(Type::String) || nm->s.empty()) {
            err = "tools: every tool needs a name";
            return "";
        }
        const JsonValue* params = tool->get("parameters");
        if (!params) params = tool->get("input_schema");
        JsonValue flat;
        if (flatten_union(params, flat)) params = &flat;
        const JsonValue* props = params && params->is(Type::Object) ? params->get("properties") : nullptr;
        std::set<std::string> required;
        if (const JsonValue* r = params && params->is(Type::Object) ? params->get("required") : nullptr) {
            for (const JsonValue& n : r->items) if (n.is(Type::String)) required.insert(n.s);
        }
        std::string fn_id = "fn" + std::to_string(ti);
        if (form.json_args) {   // one JSON object of the parameter schema (any object when the tool declares none)
            JsonValue any;
            any.type = Type::Object;
            any.set("type", json_string("object"));
            const JsonValue* schema = params && params->is(Type::Object) ? params : &any;
            std::string args;
            try {
                SchemaDocument d = build_schema_document(*schema);
                args = c.add_schema(fn_id + "-args", *d.root);
            } catch (const std::exception& e) {
                err = "tools: " + nm->s + ": " + e.what();
                return "";
            }
            std::string mid = form.fn_mid;
            const std::string quoted = json_string(nm->s).dump();
            for (size_t p = mid.find("{name}"); p != std::string::npos; p = mid.find("{name}", p + quoted.size()))
                mid.replace(p, 6, quoted);
            fns.push_back(c.add_rule(fn_id, literal(form.fn_open + nm->s + mid) + " " + args + " " + literal(form.fn_close)));
            continue;
        }
        std::vector<std::string> req_items, opt_items, req_items_strict;
        if (props && props->is(Type::Object)) {
            for (const auto& m : props->members) {
                const JsonValue* ps = deref(params, &m.second);
                JsonValue any_schema;   // `true` and a missing target are the empty schema
                if (ps && ps->is(Type::Bool) && !ps->b) {   // `false`: no value is valid
                    if (required.count(m.first)) {
                        err = "tools: " + nm->s + "." + m.first + ": required parameter has the schema false, no value is valid";
                        return "";
                    }
                    continue;
                }
                if (!ps || ps->is(Type::Bool)) {
                    any_schema.type = Type::Object;
                    ps = &any_schema;
                }
                const JsonValue* ty = ps && ps->is(Type::Object) ? ps->get("type") : nullptr;
                const JsonValue* en = ps && ps->is(Type::Object) ? ps->get("enum") : nullptr;
                const auto choices = ps && ps->is(Type::Object) ? string_choice_union(*ps) : std::vector<std::string>{};
                bool raw = false;
                std::string value;
                bool typed = ps && ps->is(Type::Object) &&
                             (ps->get("anyOf") || ps->get("oneOf") || ps->get("allOf") || ps->get("const") ||
                              ps->get("properties") || ps->get("items"));
                if (en && en->is(Type::Array) && !en->items.empty()) {
                    bool all_str = std::all_of(en->items.begin(), en->items.end(),
                                               [](const JsonValue& v) { return v.is(Type::String); });
                    if (all_str) {
                        std::vector<std::string> vals;
                        for (const JsonValue& v : en->items) vals.push_back(literal(v.s));
                        value = c.add_rule(fn_id + "-" + m.first + "-enum", "(" + join(vals, " | ") + ")");
                        raw = true;
                    }
                } else if (!choices.empty()) {
                    value = c.add_rule(fn_id + "-" + m.first + "-choices", "(" + join(choices, " | ") + ")");
                    raw = true;
                } else if (ty && is_text_type(*ty)) {
                    raw = true;
                } else if (text_union(ps, params)) {
                    raw = true;
                } else if (!ty && !typed) {
                    raw = true;
                }
                if (raw && value.empty()) {
                    if (text_rule.empty()) text_rule = free_text_rule(c, form);
                    value = text_rule;
                }
                if (!raw) {
                    try {
                        SchemaDocument d = build_schema_document(*ps, params);
                        value = c.add_schema(fn_id + "-" + m.first, *d.root);
                    } catch (const std::exception& e) {
                        err = "tools: " + nm->s + "." + m.first + ": " + e.what();
                        return "";
                    }
                }
                if (value.empty()) {
                    err = "tools: " + nm->s + "." + m.first + ": no rule";
                    return "";
                }
                const std::string item_rule =
                    literal(form.param_open + m.first + (raw ? form.param_mid_text : form.param_mid_value)) + " " + value + " " + literal(form.param_close);
                const bool is_req = required.count(m.first) != 0;
                if (is_req) {   // the same item with the strict text rule, used where more required parameters follow
                    std::string item_strict = item_rule;
                    if (raw && value == text_rule) {
                        if (text_rule_strict.empty()) text_rule_strict = free_text_rule(c, form, true);
                        if (text_rule_strict.empty()) text_rule_strict = text_rule;
                        item_strict = literal(form.param_open + m.first + form.param_mid_text) + " " + text_rule_strict + " " + literal(form.param_close);
                    }
                    req_items_strict.push_back(item_strict);
                    req_items.push_back(item_rule);
                } else {
                    opt_items.push_back(item_rule);
                }
            }
        }
        // As llama.cpp's Qwen3-Coder parser (common/chat-peg-parser.cpp permute, parsers/qwen3-coder.cpp): the required
        // parameters in any order, each once (one rule per set still to write; past max_permute they keep the declared
        // order), then the optional ones in any order, repeatable.
        std::string body;
        const size_t n = req_items.size();
        if (n == 1 || n > opt.max_permute) {
            for (size_t i = 0; i < n; ++i)
                body += (i + 1 < n ? req_items_strict[i] : req_items[i]) + " ";
        } else if (n > 1) {
            std::vector<std::string> req_rule((size_t) 1 << n);
            for (size_t remaining = 1; remaining < ((size_t) 1 << n); ++remaining) {
                std::vector<std::string> alts;
                for (size_t i = 0; i < n; ++i) {
                    const size_t bit = (size_t) 1 << i;
                    if (!(remaining & bit)) continue;
                    alts.push_back(remaining & ~bit ? req_items_strict[i] + " " + req_rule[remaining & ~bit] : req_items[i]);
                }
                req_rule[remaining] = c.add_rule(fn_id + "-req" + std::to_string(remaining), join(alts, " | "));
            }
            body = req_rule[((size_t) 1 << n) - 1] + " ";
        }
        if (!opt_items.empty()) body += "(" + c.add_rule(fn_id + "-opt", join(opt_items, " | ")) + ")* ";
        fns.push_back(c.add_rule(fn_id, literal(form.fn_open + nm->s + form.fn_mid) + " " + body + literal(form.fn_close)));
    }
    const std::string one = "(" + join(fns, " | ") + ")";
    const bool shared_block = form.calls_share_block && opt.multiple_calls;
    const std::string call_rule =
        c.add_rule("call", literal(form.call_open) + " " + (shared_block ? one + " (" + literal("\n") + " " + one + ")*" : one) + " " + literal(form.call_close));
    std::string root = opt.multiple_calls && !form.calls_share_block ? call_rule + " ([ \\t\\n]* " + call_rule + ")*" : call_rule;
    if (!opt.answer_schema.empty()) {
        JsonValue answer;
        if (!read_json(opt.answer_schema, answer, err)) return "";
        try {
            SchemaDocument d = build_schema_document(answer);
            root = "(" + root + ") | " + c.add_schema("answer", *d.root);
        } catch (const std::exception& e) {
            err = std::string("schema: ") + e.what();
            return "";
        }
    }
    c.add_rule("root", root);
    try {
        c.check_errors();
    } catch (const std::exception& e) {
        err = std::string("tools: ") + e.what();
        return "";
    }
    return c.format_grammar();
}

namespace {
void collect_names(const JsonValue& tools, std::vector<std::string>& names) {
    for (const JsonValue& t : tools.items) {
        const JsonValue* f = t.is(Type::Object) && t.get("function") ? t.get("function") : &t;
        const JsonValue* nm = f->is(Type::Object) ? f->get("name") : nullptr;
        if (nm && nm->is(Type::String)) names.push_back(nm->s);
    }
}

// A client may send a schema whose $ref names a $defs entry it dropped (some clients forward properties but not
// $defs).  The reference cannot resolve; `true` (the empty schema) stands in for it so the tool stays callable,
// while every other parameter keeps its constraints.  The same for a file or URL reference this build does not
// read.  (0.7.1's replace_dangling_refs.)
const JsonValue* deref_pointer(const JsonValue& root, const JsonValue& ref) {
    if (!ref.is(Type::String) || ref.s.compare(0, 2, "#/") != 0) return nullptr;
    const std::string& p = ref.s;
    const JsonValue* cur = &root;
    size_t i = 2;
    while (i <= p.size() && cur != nullptr) {
        size_t j = p.find('/', i);
        const std::string raw = p.substr(i, j == std::string::npos ? std::string::npos : j - i);
        std::string tok;
        for (size_t k = 0; k < raw.size(); ++k) {
            if (raw[k] == '~' && k + 1 < raw.size() && (raw[k + 1] == '0' || raw[k + 1] == '1')) {
                tok += raw[++k] == '0' ? '~' : '/';
            } else {
                tok += raw[k];
            }
        }
        if (cur->is(Type::Object)) {
            cur = cur->get(tok);
        } else if (cur->is(Type::Array)) {
            if (tok.empty() || tok.find_first_not_of("0123456789") != std::string::npos) return nullptr;
            const size_t idx = (size_t) std::strtoull(tok.c_str(), nullptr, 10);
            cur = idx < cur->items.size() ? &cur->items[idx] : nullptr;
        } else {
            return nullptr;
        }
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return cur;
}

void drop_dangling_refs(JsonValue& node, const JsonValue& root) {
    if (node.is(Type::Object)) {
        const JsonValue* ref = node.get("$ref");
        if (ref && (!ref->is(Type::String) || deref_pointer(root, *ref) == nullptr)) {
            node = JsonValue();
            node.type = JsonValue::Type::Bool;
            node.b = true;
            return;
        }
        for (auto& m : node.members) drop_dangling_refs(m.second, root);
    } else if (node.is(Type::Array)) {
        for (JsonValue& v : node.items) drop_dangling_refs(v, root);
    }
}

// the parameters object of each tool is its own $ref document: fix it in place
void drop_tool_refs(JsonValue& tool) {
    for (auto& m : tool.members) {
        if (m.first == "parameters") drop_dangling_refs(m.second, m.second);
        else if (m.first == "function") drop_tool_refs(m.second);
    }
}
}  // namespace

RequestGrammar grammar_from_request(const std::string& grammar_json, std::string& err) {
    RequestGrammar out;
    JsonValue req;
    if (!read_json(grammar_json, req, err)) return out;
    const JsonValue* kind = req.is(Type::Object) ? req.get("kind") : nullptr;
    if (!kind || !kind->is(Type::String)) {
        err = "grammar: missing kind";
        return out;
    }
    if (const JsonValue* think = req.get("think"); think && think->is(Type::Bool)) out.think = think->b;
    std::string gbnf;
    if (kind->s == "text") {   // no grammar
        if (const JsonValue* calls = req.get("calls"); calls && calls->is(Type::Bool)) out.calls = calls->b;
        return out;
    }
    if (kind->s == "json_object" || kind->s == "json_schema") {
        std::string schema = R"({"type":"object"})";
        if (kind->s == "json_schema") {
            const JsonValue* sch = req.get("schema");
            if (!sch) {
                err = "grammar: json_schema needs a schema";
                return out;
            }
            JsonValue fixed = *sch;
            drop_dangling_refs(fixed, fixed);
            schema = fixed.dump();
        }
        if (const JsonValue* tools = req.get("tools")) {   // tool calls or the JSON answer, from the first answer token
            if (!tools->is(Type::Array)) {
                err = "grammar: tools needs an array";
                return out;
            }
            JsonValue fixed_tools = *tools;
            for (JsonValue& t : fixed_tools.items) if (t.is(Type::Object)) drop_tool_refs(t);
            collect_names(fixed_tools, out.call_names);
            ToolGrammarOptions opt;
            opt.answer_schema = schema;
            gbnf = tool_call_gbnf(fixed_tools.dump(), opt, err);
        } else {
            gbnf = json_schema_to_gbnf(schema, err);
        }
    } else if (kind->s == "tools") {
        const JsonValue* tools = req.get("tools");
        if (!tools || !tools->is(Type::Array)) {
            err = "grammar: tools needs an array";
            return out;
        }
        std::string only;   // a named choice
        if (const JsonValue* tc = req.get("tool_choice")) {
            if (tc->is(Type::String) && tc->s == "none") return out;
            if (tc->is(Type::String) && tc->s == "required") out.must_call = true;
            if (tc->is(Type::Object)) {
                const JsonValue* fn = tc->get("function");
                const JsonValue* nm = fn && fn->is(Type::Object) ? fn->get("name") : tc->get("name");
                if (nm && nm->is(Type::String)) only = nm->s;
            }
        }
        JsonValue list = *tools;
        if (!only.empty()) {
            list.items.clear();
            for (const JsonValue& t : tools->items) {
                const JsonValue* f = t.is(Type::Object) && t.get("function") ? t.get("function") : &t;
                const JsonValue* nm = f->is(Type::Object) ? f->get("name") : nullptr;
                if (nm && nm->is(Type::String) && nm->s == only) list.items.push_back(t);
            }
        }
        for (JsonValue& t : list.items) if (t.is(Type::Object)) drop_tool_refs(t);
        collect_names(list, out.call_names);
        gbnf = tool_call_gbnf(list.dump(), ToolGrammarOptions{}, err);
        if (!tool_form().trigger_pattern.empty()) out.triggers.patterns = {tool_form().trigger_pattern};
        else out.triggers.words = {tool_form().trigger};
    } else {
        err = "grammar: unknown kind '" + kind->s + "'";
        return out;
    }
    if (gbnf.empty()) return out;
    out.grammar = Grammar::parse(gbnf, err);
    return out;
}

}  // namespace basalt::program::grammar
