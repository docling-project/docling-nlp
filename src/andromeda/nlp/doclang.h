//-*-C++-*-
#pragma once

#include <andromeda/nlp/doclang_tokens.h>
#include <cmath>
#include <sstream>

namespace andromeda::doclang
{
  using model_list = std::vector<std::shared_ptr<base_nlp_model>>;

  // The SDK computes suffix counts on first write if the entity table is
  // absent. Populate it explicitly for queries before write and on reruns.
  inline std::vector<::doclang::EntityRecord> entities_for(
    const std::vector<::doclang::InstanceRecord>& rows)
  {
    std::map<std::tuple<std::string, std::string, std::string>, std::uint32_t> counts;
    for(const auto& row:rows)
      {
        std::istringstream input(row.name);
        std::vector<std::string> words;
        for(std::string word; input >> word;) words.push_back(word);
        std::string suffix;
        for(auto it=words.rbegin(); it!=words.rend(); ++it)
          {
            suffix = suffix.empty() ? *it : *it + " " + suffix;
            ++counts[{row.type, row.subtype, suffix}];
          }
      }
    std::vector<::doclang::EntityRecord> result;
    result.reserve(counts.size());
    for(const auto& [key, count]:counts)
      {
        const auto& [type, subtype, name] = key;
        result.push_back({type, subtype, name, document::hash(name), count});
      }
    return result;
  }

  struct annotations
  {
    std::vector<::doclang::PropertyRecord> properties;
    std::vector<::doclang::InstanceRecord> instances;
    std::vector<::doclang::RelationRecord> relations;

    void append(const subject<TEXT>& subj, const tokenizer& index,
                const std::string& path, const std::string& text)
    {
      for(const auto& p:subj.properties)
        properties.push_back({p.get_type(), path, p.get_label(), p.get_conf()});

      for(const auto& inst:subj.instances)
        {
          const auto [i, j] = index.source_span(inst.get_char_range());
          instances.push_back({inst.get_type(), inst.get_subtype(), path, inst.get_conf(),
                               inst.get_ehash(), inst.get_ihash(), i, j,
                               inst.get_name(), text.substr(i, j-i)});
        }
      for(const auto& r:subj.relations)
        relations.push_back({r.get_name(), r.get_conf(), r.get_hash_i(), r.get_hash_j()});
    }

    void replace(document& doc) const
    {
      for(const auto& p:properties)
        if(not std::isfinite(p.confidence)) throw std::invalid_argument("Invalid property confidence");
      for(const auto& i:instances)
        if(not std::isfinite(i.conf)) throw std::invalid_argument("Invalid instance confidence");
      for(const auto& r:relations)
        if(not std::isfinite(r.conf)) throw std::invalid_argument("Invalid relation confidence");

      auto entities = entities_for(instances);
      doc.set_properties(properties);
      doc.set_instances(instances);
      doc.set_entities(entities);
      doc.set_relations(relations);
    }
  };

  template<class Callback>
  void visit_text(const document& doc, ::doclang::Cursor items, Callback& process,
                  bool in_picture=false)
  {
    while(auto item=items.next())
      {
        const auto& path = item->xpath.value();
        const auto& name = item->name;
        if(name=="table")
          {
            // The aggregate text loses cell boundaries and embedded newlines.
            // DocLang numbers nonblank text and CDATA fragments together.
            for(std::size_t n=1; ; ++n)
              {
                auto fragment = path + "/text()[" + std::to_string(n) + "]";
                auto text = doc.at(fragment, "text");
                if(text.empty()) break;
                process("table_text", fragment, text);
              }
            doc.at(path, "text"); // clear the expected end-of-table lookup error
          }
        else if(name=="picture" or name=="figure")
          visit_text(doc, doc.iterate_items(path), process, true);
        else if(name!="location" and name!="src" and name!="marker" and name!="ldiv")
          {
            if(not item->text.empty()) process(name, path, item->text);
            if(in_picture and name!="list_item")
              visit_text(doc, doc.iterate_items(path), process, true);
          }
      }
  }

  inline std::size_t apply_models(document& doc, const model_list& models,
                                  std::size_t progress_every=25)
  {
    if(not doc.valid()) throw std::invalid_argument("Invalid DocLang document");
    annotations result;
    tokenizer index;
    const auto name = doc.source_path();
    const auto hash = utils::to_reproducible_hash(name);
    std::size_t count = 0;
    auto process = [&](const std::string& type, const std::string& path, const std::string& text)
    {
      ++count;
      if(progress_every and count%progress_every==0)
        LOG_S(INFO) << "DocLang subject " << count << " at " << path;

      // Equal text at distinct paths has a shared entity but different occurrences.
      auto path_hash = utils::combine_hash(hash, utils::to_reproducible_hash(path));
      subject<TEXT> subj(path_hash, name + "#" + path);
      subj.set_self_ref(path);
      index.prepare(subj, text);
      subj.set_type(type);
      subj.payload = {{"doclang_xpath", path}, {"doclang_name", type}};
      for(auto& model:models) model->apply(subj);
      result.append(subj, index, path, text);
    };
    visit_text(doc, doc.iterate_items(), process);
    result.replace(doc);
    return count;
  }
}
