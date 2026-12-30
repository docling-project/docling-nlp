//-*-C++-*-
#pragma once

#include <doclang.hpp>
#include <algorithm>
#include <map>
#include <stdexcept>

namespace andromeda::doclang
{
  using document = ::doclang::DoclangXDocument;
  using byte_range = base_types::range_type;

  // A flat list item's text follows its empty ldiv. Only the logical item
  // cursor includes that text (and excludes markers and location metadata).
  inline std::string source_text(const document& doc, const std::string& xpath)
  {
    auto step = xpath.rfind("/ldiv[");
    if(step!=std::string::npos and xpath.find('/', step+1)==std::string::npos)
      {
        auto items = doc.iterate_items(xpath.substr(0, step));
        while(auto item=items.next())
          {
            if(item->xpath==xpath) return item->text;
          }
        throw std::invalid_argument("Unknown list item: " + xpath);
      }
    auto text = doc.at(xpath, "text");
    if(not doc.last_error().empty()) throw std::invalid_argument(doc.last_error());
    return text;
  }

  struct token_span
  {
    byte_range characters;
    byte_range words;
    bool word_match;
  };

  // The normalisers are reused within one run. Only the current subject's
  // byte mapping survives, and it is never stored in the document.
  class tokenizer
  {
  public:
    void prepare(subject<TEXT>& subj, const std::string& text)
    {
      if(not subj.set_text(text) or not subj.set_tokens(chars, normalizer, &source))
        throw std::invalid_argument("Expected nonempty UTF-8 subject text");
    }

    byte_range source_span(byte_range normalized) const
    {
      const auto [i, j] = normalized;
      if(i>=j or j>source.size()) throw std::out_of_range("Invalid model byte range");
      return {source[i][0], source[j-1][1]};
    }

    token_span tokens(subject<TEXT>& subj, byte_range bytes) const
    {
      // Each normalized byte maps to a whole source character or decorated
      // letter. Reject offsets inside a multibyte or removed character.
      const auto first = std::lower_bound(source.begin(), source.end(), bytes[0],
        [](const byte_range& entry, auto pos) { return entry[0]<pos; });
      const auto last = std::upper_bound(first, source.end(), bytes[1],
        [](auto pos, const byte_range& entry) { return pos<entry[1]; });
      if(first==last or (*first)[0]!=bytes[0] or (*(last-1))[1]!=bytes[1])
        throw std::invalid_argument("Span does not align with source byte boundaries");

      byte_range normalized = {std::size_t(first-source.begin()), std::size_t(last-source.begin())};
      auto words = subj.get_word_token_range(normalized);
      return {subj.get_char_token_range(normalized), words,
              base_instance::matches_word_tokens(subj.get_word_tokens(), words, normalized)};
    }

  private:
    std::shared_ptr<utils::char_normaliser> chars = std::make_shared<utils::char_normaliser>(false);
    std::shared_ptr<utils::text_normaliser> normalizer = std::make_shared<utils::text_normaliser>(false);
    std::vector<byte_range> source;
  };

  inline std::vector<token_span> token_ranges(
    const document& doc, const std::vector<::doclang::InstanceRecord>& rows)
  {
    if(doc.annotations_stale()) throw std::invalid_argument("Annotations are stale");
    std::map<std::string, std::vector<std::size_t>> groups;
    for(std::size_t i=0; i<rows.size(); ++i) groups[rows[i].xpath].push_back(i);

    std::vector<token_span> result(rows.size());
    tokenizer index;
    for(const auto& [path, indices]:groups)
      {
        const auto text = source_text(doc, path);
        subject<TEXT> subj;
        index.prepare(subj, text);
        for(auto i:indices)
          {
            const auto& row = rows[i];
            if(row.char_i>=row.char_j or row.char_j>text.size() or
               text.compare(row.char_i, row.char_j-row.char_i, row.original)!=0)
              throw std::invalid_argument("Source span does not match original at " + path);
            result[i] = index.tokens(subj, {row.char_i, row.char_j});
          }
      }
    return result;
  }

  inline token_span token_ranges(const document& doc, const ::doclang::InstanceRecord& row)
  {
    return token_ranges(doc, std::vector<::doclang::InstanceRecord>{row}).front();
  }
}
