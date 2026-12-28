// src/program/grammar/schema_tools.cpp - intentionally empty after the v5 rebase.
//
// The tool-call grammar (tool_call_gbnf, set_tool_form, tool_form and their JSON helpers) lives in schema.cpp:
// the merged request-grammar path shares its schema-tree helpers (split_text_branches, deref, literal, join) with
// the tool grammar, so keeping a single definition there avoids duplicate symbols at link time. This translation
// unit is retained for the grammar library's build graph.
#include "basalt/program/grammar/schema.hpp"

namespace basalt::program::grammar {
}  // namespace basalt::program::grammar
