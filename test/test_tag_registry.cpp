#include "tag_registry.hpp"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace
{
const std::vector<std::string> loaded{"Custom48h12", "36h11"};

TagRegistry nested()
{
    return TagRegistry({0, 1}, {"landing_tag_outer", "landing_tag_inner"}, {0.30, 0.08}, {"Custom48h12", "36h11"}, loaded);
}
} // namespace

TEST(CanonicalFamily, StripsTheLibraryPrefixOnly)
{
    EXPECT_EQ(canonical_family("tagCustom48h12"), "Custom48h12");
    EXPECT_EQ(canonical_family("Custom48h12"), "Custom48h12");
    EXPECT_EQ(canonical_family("tag36h11"), "36h11");
    EXPECT_EQ(canonical_family("36h11"), "36h11");
    EXPECT_EQ(canonical_family("tag"), "tag");
    EXPECT_EQ(canonical_family(""), "");
}

TEST(TagRegistry, MatchesFamilyAndId)
{
    const TagRegistry tags = nested();
    EXPECT_TRUE(tags.tracked("tagCustom48h12", 0));
    EXPECT_EQ(tags.frame("tagCustom48h12", 0), "landing_tag_outer");
    EXPECT_DOUBLE_EQ(tags.size("tagCustom48h12", 0, 0.5), 0.30);
    EXPECT_TRUE(tags.tracked("tag36h11", 1));
    EXPECT_EQ(tags.frame("tag36h11", 1), "landing_tag_inner");
    EXPECT_DOUBLE_EQ(tags.size("tag36h11", 1, 0.5), 0.08);
}

TEST(TagRegistry, RejectsTheSameIdOfAnotherFamily)
{
    const TagRegistry tags = nested();
    EXPECT_FALSE(tags.tracked("tag36h11", 0));
    EXPECT_FALSE(tags.tracked("tagCustom48h12", 1));
    EXPECT_FALSE(tags.tracked("tag36h11", 2));
    EXPECT_NE(tags.frame("tag36h11", 0), "landing_tag_outer");
    EXPECT_DOUBLE_EQ(tags.size("tag36h11", 0, 0.5), 0.5);
}

TEST(TagRegistry, KeepsEqualIdsOfTwoFamiliesApart)
{
    const TagRegistry tags({0, 0}, {"a", "b"}, {0.3, 0.1}, {"tagCustom48h12", "36h11"}, loaded);
    EXPECT_EQ(tags.frame("tagCustom48h12", 0), "a");
    EXPECT_EQ(tags.frame("tag36h11", 0), "b");
    EXPECT_DOUBLE_EQ(tags.size("tag36h11", 0, 0.5), 0.1);
}

TEST(TagRegistry, WithoutFamiliesAnIdMatchesInAnyFamily)
{
    const TagRegistry tags({9, 14}, {"base", "object"}, {0.05, 0.02}, {}, {"36h11"});
    EXPECT_TRUE(tags.tracked("tag36h11", 9));
    EXPECT_TRUE(tags.tracked("tag25h9", 9));
    EXPECT_FALSE(tags.tracked("tag36h11", 1));
    EXPECT_EQ(tags.frame("tag36h11", 14), "object");
    EXPECT_DOUBLE_EQ(tags.size("tag36h11", 14, 1.0), 0.02);
}

TEST(TagRegistry, WithoutTagsEverythingIsTrackedUnderItsGenericName)
{
    const TagRegistry tags({}, {}, {}, {}, {"36h11"});
    EXPECT_TRUE(tags.tracked("tag36h11", 7));
    EXPECT_EQ(tags.frame("tag36h11", 7), "tag36h11:7");
    EXPECT_DOUBLE_EQ(tags.size("tag36h11", 7, 1.0), 1.0);
}

TEST(TagRegistry, RejectsInconsistentConfigurations)
{
    EXPECT_THROW(TagRegistry({0, 1}, {"a"}, {}, {}, loaded), std::runtime_error);
    EXPECT_THROW(TagRegistry({0, 1}, {}, {0.1}, {}, loaded), std::runtime_error);
    EXPECT_THROW(TagRegistry({0, 1}, {"a", "b"}, {}, {"36h11"}, loaded), std::runtime_error);
    // a family that the detector does not load would silently never be seen
    EXPECT_THROW(TagRegistry({0}, {"a"}, {}, {"25h9"}, loaded), std::runtime_error);
    EXPECT_THROW(TagRegistry({0, 0}, {"a", "b"}, {}, {"36h11", "tag36h11"}, loaded), std::runtime_error);
}

TEST(TagRegistry, RejectsImpossibleTags)
{
    const auto single = [](int64_t id, double size) { return TagRegistry({id}, {"a"}, {size}, {"36h11"}, loaded); };
    EXPECT_NO_THROW(single(0, 0.1));
    EXPECT_THROW(single(-1, 0.1), std::runtime_error);
    for(const double size : {0.0, -0.1, std::nan(""), std::numeric_limits<double>::infinity()}) {
        EXPECT_THROW(single(0, size), std::runtime_error) << size;
    }
    // the same transform name for two tags
    EXPECT_THROW(TagRegistry({0, 1}, {"a", "a"}, {}, {"Custom48h12", "36h11"}, loaded), std::runtime_error);
    EXPECT_THROW(TagRegistry({0, 1}, {"a", ""}, {}, {"Custom48h12", "36h11"}, loaded), std::runtime_error);
    // without families the id alone has to be unique
    EXPECT_THROW(TagRegistry({3, 3}, {"a", "b"}, {}, {}, loaded), std::runtime_error);
}

TEST(TagRegistry, RejectsIdsThatAreNeverDecoded)
{
    const std::map<std::string, uint32_t> codes{{"Custom48h12", 1}, {"36h11", 2}};
    EXPECT_NO_THROW(nested().check_codes(codes));
    EXPECT_NO_THROW(TagRegistry().check_codes(codes));
    EXPECT_THROW(TagRegistry({1}, {"a"}, {}, {"Custom48h12"}, loaded).check_codes(codes), std::runtime_error);
    EXPECT_THROW(TagRegistry({2}, {"a"}, {}, {"tag36h11"}, loaded).check_codes(codes), std::runtime_error);
    // without families any loaded family may hold the id
    EXPECT_NO_THROW(TagRegistry({1}, {"a"}, {}, {}, loaded).check_codes(codes));
    EXPECT_THROW(TagRegistry({2}, {"a"}, {}, {}, loaded).check_codes(codes), std::runtime_error);
}

TEST(TagRegistry, WithoutFramesNothingIsFilteredEvenWithIds)
{
    const TagRegistry tags({1}, {}, {0.08}, {"36h11"}, loaded);
    EXPECT_TRUE(tags.tracked("tag36h11", 1));
    EXPECT_TRUE(tags.tracked("tag36h11", 5));
    EXPECT_TRUE(tags.tracked("tagCustom48h12", 1));
    EXPECT_EQ(tags.frame("tag36h11", 1), "tag36h11:1");
    EXPECT_DOUBLE_EQ(tags.size("tag36h11", 1, 0.5), 0.08);
    EXPECT_DOUBLE_EQ(tags.size("tagCustom48h12", 1, 0.5), 0.5);
}

TEST(AcceptDetection, FiltersHammingAndMargin)
{
    EXPECT_TRUE(accept_detection(1, 0.0, 1, 0.0));
    EXPECT_FALSE(accept_detection(2, 100.0, 1, 0.0));
    EXPECT_TRUE(accept_detection(0, 30.0, 1, 30.0));
    EXPECT_FALSE(accept_detection(0, 29.9, 1, 30.0));
    EXPECT_FALSE(accept_detection(0, std::nan(""), 1, 30.0));
}
