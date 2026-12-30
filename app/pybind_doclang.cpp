//-*-C++-*-
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "libraries.h"
#include "andromeda.h"
#include "andromeda/nlp/doclang.h"

namespace nb = nanobind;
using namespace nb::literals;
namespace nlp = andromeda::doclang;

namespace
{
  class DocLangXNlp
  {
  public:
    DocLangXNlp() = default;
    explicit DocLangXNlp(const std::string& expr) { initialise(expr); }

    bool initialise(const std::string& expr)
    {
      models.clear();
      error.clear();
      ready = andromeda::to_models(expr, models, true);
      expression = ready ? expr : "";
      if(not ready) error = "could not initialise models: " + expr;
      return ready;
    }

    bool apply(nlp::document& doc, std::size_t progress_every)
    {
      if(not ready)
        {
          error = "models have not been initialised";
          return false;
        }
      error.clear();
      try
        {
          nlp::apply_models(doc, models, progress_every);
          return true;
        }
      catch(const std::exception& e)
        {
          error = e.what();
          return false;
        }
    }

    std::vector<std::string> names() const
    {
      std::vector<std::string> result;
      for(const auto& model:models) result.push_back(model->get_key());
      return result;
    }

    bool ready = false;
    std::string expression, error;
    nlp::model_list models;
  };

  ::doclang::InstanceRecord instance(const nb::dict& row)
  {
    ::doclang::InstanceRecord result;
    result.xpath = nb::cast<std::string>(row["xpath"]);
    result.char_i = nb::cast<std::uint64_t>(row["char_i"]);
    result.char_j = nb::cast<std::uint64_t>(row["char_j"]);
    result.original = nb::cast<std::string>(row["original"]);
    return result;
  }

  nb::dict as_dict(const nlp::token_span& span)
  {
    nb::dict row;
    row["ctok_i"] = span.characters[0];
    row["ctok_j"] = span.characters[1];
    row["wtok_i"] = span.words[0];
    row["wtok_j"] = span.words[1];
    row["wtok-match"] = span.word_match;
    return row;
  }
}

NB_MODULE(_runner, m)
{
  // Wheels need the installed resources, not the source tree used by CMake.
  auto package = nb::module_::import_("docling_nlp");
  std::filesystem::path file(nb::cast<std::string>(package.attr("__file__")));
  andromeda::glm_variables::set_resources_dir(file.parent_path() / "resources");

  // DoclangXDocument is registered by DocLang. Borrow it for the call only.
  nb::class_<DocLangXNlp>(m, "DocLangXNlp")
    .def(nb::init<>())
    .def(nb::init<const std::string&>(), "models"_a)
    .def("initialise", &DocLangXNlp::initialise, "models"_a)
    .def("apply", &DocLangXNlp::apply, "doc"_a, "progress_every"_a=25)
    .def("models", &DocLangXNlp::names)
    .def("initialised", [](const DocLangXNlp& self) { return self.ready; })
    .def("model_expr", [](const DocLangXNlp& self) { return self.expression; })
    .def("last_error", [](const DocLangXNlp& self) { return self.error; });

  m.def("source_text", &nlp::source_text, "doc"_a, "xpath"_a);
  m.def("token_ranges", [](const nlp::document& doc, const nb::dict& row)
    {
      return as_dict(nlp::token_ranges(doc, instance(row)));
    }, "doc"_a, "instance"_a);
  m.def("token_ranges", [](const nlp::document& doc, const nb::sequence& rows)
    {
      std::vector<::doclang::InstanceRecord> records;
      records.reserve(nb::len(rows));
      for(auto row:rows) records.push_back(instance(nb::cast<nb::dict>(row)));
      nb::list results;
      for(const auto& span:nlp::token_ranges(doc, records)) results.append(as_dict(span));
      return results;
    }, "doc"_a, "instances"_a);
}
