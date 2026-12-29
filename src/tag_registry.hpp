#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// libapriltag reports "tagCustom48h12" while the parameters use "Custom48h12".
// Both spellings name the same family.
inline std::string canonical_family(const std::string& name)
{
    static const std::string prefix = "tag";
    return name.size() > prefix.size() && name.compare(0, prefix.size(), prefix) == 0 ? name.substr(prefix.size()) : name;
}

// A minimum margin of zero or less keeps every margin. An undefined margin never passes a real minimum.
inline bool accept_detection(const int hamming, const double decision_margin, const int max_hamming, const double min_decision_margin)
{
    return hamming <= max_hamming && (!(min_decision_margin > 0.0) || decision_margin >= min_decision_margin);
}

// Configured frames and sizes of the tracked tags.
//
// With "tag.families" every entry belongs to exactly one (family, id) pair, so equal ids of two families in
// one detector stay apart. Without it an id matches in any family, as in the single-family configuration.
//
// Compatibility: with an empty "tag.frames" nothing is filtered. Every decoded tag of every loaded family is
// published under its generic name "<family>:<id>", even if "tag.ids" is set. A landing configuration has to
// name its frames.
class TagRegistry {
public:
    TagRegistry() = default;

    TagRegistry(const std::vector<int64_t>& ids,
                const std::vector<std::string>& frames,
                const std::vector<double>& sizes,
                const std::vector<std::string>& families,
                const std::vector<std::string>& loaded_families)
      : match_family(!families.empty())
    {
        check_length(ids.size(), frames.size(), "frames");
        check_length(ids.size(), sizes.size(), "sizes");
        check_length(ids.size(), families.size(), "families");

        std::set<std::string> loaded;
        for(const std::string& family : loaded_families) { loaded.insert(canonical_family(family)); }

        std::set<Key> seen;
        std::set<std::string> names;
        for(const std::string& name : frames) {
            if(name.empty()) { throw std::runtime_error("Tag frame names must not be empty."); }
            // two tags under one name would alternate as the same transform
            if(!names.insert(name).second) { throw std::runtime_error("Tag frame '" + name + "' is configured twice."); }
        }
        for(const double size : sizes) {
            if(!std::isfinite(size) || !(size > 0.0)) { throw std::runtime_error("Tag sizes must be positive and finite."); }
        }
        for(size_t i = 0; i < ids.size(); i++) {
            const Key tag = key(match_family ? families[i] : std::string(), ids[i]);
            if(ids[i] < 0) { throw std::runtime_error("Tag id " + std::to_string(ids[i]) + " is negative."); }
            if(match_family && !loaded.count(tag.first)) {
                throw std::runtime_error("Family '" + families[i] + "' in 'tag.families' is not loaded by the detector.");
            }
            if(!seen.insert(tag).second) {
                throw std::runtime_error("Tag " + (match_family ? families[i] + ":" : std::string()) + std::to_string(ids[i]) + " is configured twice.");
            }
            if(!frames.empty()) { tag_frames[tag] = frames[i]; }
            if(!sizes.empty()) { tag_sizes[tag] = sizes[i]; }
        }
        tags = std::move(seen);
    }

    // Number of codes that the detector really decodes, per family. A tag beyond it would silently never be seen.
    void check_codes(const std::map<std::string, uint32_t>& codes) const
    {
        for(const Key& tag : tags) {
            bool decodable = false;
            for(const auto& family : codes) {
                decodable |= (!match_family || canonical_family(family.first) == tag.first) && tag.second < static_cast<int64_t>(family.second);
            }
            if(!decodable) {
                throw std::runtime_error("Tag id " + std::to_string(tag.second) + " is not among the decoded codes" + (match_family ? " of " + tag.first : std::string()) + ".");
            }
        }
    }

    // Without configured frames every tag is tracked under its generic name.
    bool tracked(const std::string& family, const int64_t id) const
    {
        return tag_frames.empty() || tag_frames.count(key(family, id));
    }

    std::string frame(const std::string& family, const int64_t id) const
    {
        const auto it = tag_frames.find(key(family, id));
        return it != tag_frames.end() ? it->second : family + ":" + std::to_string(id);
    }

    double size(const std::string& family, const int64_t id, const double default_size) const
    {
        const auto it = tag_sizes.find(key(family, id));
        return it != tag_sizes.end() ? it->second : default_size;
    }

private:
    using Key = std::pair<std::string, int64_t>;

    static void check_length(const size_t ids, const size_t values, const std::string& name)
    {
        if(values != 0 && values != ids) {
            throw std::runtime_error("Number of tag ids (" + std::to_string(ids) + ") and " + name + " (" + std::to_string(values) + ") mismatch!");
        }
    }

    Key key(const std::string& family, const int64_t id) const
    {
        return {match_family ? canonical_family(family) : std::string(), id};
    }

    bool match_family = false;
    std::set<Key> tags;
    std::map<Key, std::string> tag_frames;
    std::map<Key, double> tag_sizes;
};
