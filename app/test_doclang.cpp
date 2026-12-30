//-*-C++-*-
#include "libraries.h"
#include "andromeda.h"
#include "andromeda/nlp/doclang.h"

namespace nlp = andromeda::doclang;

void check(bool ok, const char* what)
{
  if(not ok) throw std::runtime_error(what);
}

int main()
{
  ::doclang::DoclangXDocument doc(
    "<doclang><text>µ 20</text><text>µ 20</text>"
    "<list><ldiv/>7<ldiv/>8</list><table><fcel/>9<fcel/>10</table>"
    "<picture><caption>Fig. 11</caption></picture></doclang>");
  nlp::model_list models;
  check(andromeda::to_models(std::string("numval"), models, true), "numval unavailable");
  check(nlp::apply_models(doc, models, 0)==7, "subject count");

  ::doclang::DoclangXDocument restored;
  restored.read_bytes(doc.write_bytes());
  auto rows = restored.instances();
  check(rows.size()==7 and rows==doc.instances(), "instances changed after save");
  check(rows[0].ehash==rows[1].ehash and rows[0].ihash!=rows[1].ihash, "occurrence identity");
  check(rows[0].char_i==3 and rows[0].char_j==5, "UTF-8 byte offsets");
  auto spans = nlp::token_ranges(restored, rows);
  check(spans[0].characters==nlp::byte_range{2,4} and
        spans[0].words==nlp::byte_range{1,2} and spans[0].word_match, "token boundaries");
  check(nlp::token_ranges(restored, rows[2]).word_match, "flat list");
  check(restored.entities().size()==6, "entity counts");
  check(restored.validate_dclx().ok(), "invalid output");

  nlp::apply_models(restored, {}, 0);
  check(restored.instances().empty() and restored.entities().empty(), "stale tables on rerun");
}
