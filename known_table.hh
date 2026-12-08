#include <unordered_map>
#include <cstdint>
#include <string>

static std::unordered_map<uint32_t, std::string>
get_table()
{
    std::unordered_map<uint32_t, std::string> m;

#include "./known_table.inl"

    return m;
}
