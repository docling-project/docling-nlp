//-*-C++-*-

#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "libraries.h"
#include "andromeda.h"
#include "andromeda/nlp/doclang.h"

namespace
{

  struct app_args
  {
    bool help = false;
    std::filesystem::path input_path;
    std::filesystem::path output_path;
    std::string models;
    std::size_t progress_every = 25;
  };

  std::vector<andromeda::model_name> available_model_names()
  {
    return {
      andromeda::SPM,
      andromeda::LAPOS,
      andromeda::LANGUAGE,
      andromeda::SEMANTIC,
      andromeda::NAME,
      andromeda::LINK,
      andromeda::CITE,
      andromeda::QUOTE,
      andromeda::NUMVAL,
      andromeda::GEOLOC,
      andromeda::PARENTHESIS,
      andromeda::EXPRESSION,
      andromeda::SENTENCE,
      andromeda::REFERENCE,
      andromeda::CUSTOM_SPM,
      andromeda::CUSTOM_CRF,
      andromeda::CUSTOM_FST,
      andromeda::MATERIAL,
      andromeda::CONN,
      andromeda::TERM,
      andromeda::VERB,
      andromeda::ABBREVIATION,
      andromeda::VAU,
      andromeda::METADATA
    };
  }

  void print_available_models()
  {
    std::cout << "\nAvailable models:\n";

    for(auto name:available_model_names())
      {
        std::cout << "  " << andromeda::to_key(name) << "\n";
      }

    std::cout << "\nModel expressions can be separated with ';' or ','.\n";
  }

  std::filesystem::path default_output_path(const std::filesystem::path& input_path)
  {
    auto output_path = input_path;
    output_path.replace_filename(input_path.stem().string() + ".nlp.dclx");
    return output_path;
  }

  bool parse_arguments(int argc, char *argv[], app_args& args)
  {
    cxxopts::Options options("nlp-on-dclx", "Apply Andromeda NLP models on a DocLang .dclx file");

    options.add_options()
      ("i,input", "input .dclx file", cxxopts::value<std::string>())
      ("m,models", "model expression, for example \"term;reference\"", cxxopts::value<std::string>())
      ("o,output", "output annotated .dclx file", cxxopts::value<std::string>()->default_value(""))
      ("progress-every", "log progress every N text elements; 0 disables periodic progress logs",
       cxxopts::value<std::size_t>()->default_value("25"))
      ("h,help", "print usage");

    auto parsed = options.parse(argc, argv);

    if(parsed.count("help"))
      {
        std::cout << options.help() << "\n";
        print_available_models();
        args.help = true;
        return true;
      }

    if(parsed.count("input")==0 or parsed.count("models")==0)
      {
        std::cout << options.help() << "\n";
        print_available_models();
        return false;
      }

    args.input_path = parsed["input"].as<std::string>();
    args.models = parsed["models"].as<std::string>();
    args.progress_every = parsed["progress-every"].as<std::size_t>();

    const std::string output = parsed["output"].as<std::string>();
    args.output_path = output.empty()? default_output_path(args.input_path):std::filesystem::path(output);

    return true;
  }

}

int main(int argc, char *argv[])
{
  loguru::init(argc, argv);

  app_args args;
  if(not parse_arguments(argc, argv, args))
    {
      return 1;
    }

  if(args.help)
    {
      return 0;
    }

  if(not std::filesystem::exists(args.input_path))
    {
      LOG_S(ERROR) << "input file does not exist: " << args.input_path.string();
      return 2;
    }

  if(args.input_path.extension()!=".dclx")
    {
      LOG_S(ERROR) << "input file must have .dclx extension: " << args.input_path.string();
      return 3;
    }

  const auto output_dir = args.output_path.parent_path();
  if(not output_dir.empty() and not std::filesystem::exists(output_dir))
    {
      std::filesystem::create_directories(output_dir);
    }

  int stage = 4;
  try
    {
      ::doclang::DoclangXDocument doc;
      doc.read(args.input_path.string());

      stage = 5;
      andromeda::doclang::model_list models;
      if(not andromeda::to_models(args.models, models, true))
        {
          LOG_S(ERROR) << "could not initialise models: " << args.models;
          return stage;
        }

      stage = 6;
      auto count = andromeda::doclang::apply_models(doc, models, args.progress_every);
      auto report = doc.validate_dclx();
      if(not report.ok())
        {
          LOG_S(ERROR) << report.errors.front().message;
          return stage;
        }
      stage = 7;
      doc.write(args.output_path.string());
      auto info = doc.overview();
      LOG_S(INFO) << "wrote annotated DocLang archive: " << args.output_path.string()
                  << " text_elements=" << count << " properties=" << info.properties
                  << " instances=" << info.instances << " relations=" << info.relations;
      return 0;
    }
  catch(const std::exception& error)
    {
      LOG_S(ERROR) << error.what();
      return stage;
    }
}
