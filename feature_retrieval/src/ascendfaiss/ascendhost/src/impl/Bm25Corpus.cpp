/*
 * -------------------------------------------------------------------------
 * This file is part of the IndexSDK project.
 * Copyright (c) 2026 Huawei Technologies Co.,Ltd.
 *
 * IndexSDK is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *
 *          http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 * -------------------------------------------------------------------------
 */

#include "ascendhost/include/impl/Bm25Corpus.h"

#include <dirent.h>
#include <fcntl.h>
#include <locale.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <wctype.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <unordered_set>

#include "ascendhost/include/impl/Bm25Error.h"
#include "ascendhost/include/impl/Bm25SearchPlan.h"

namespace ascend
{
namespace bm25
{
namespace
{
constexpr double BM25_B = 0.75, IDF_SMOOTHING = 0.5;
constexpr uint32_t MAX_TERM_FREQUENCY = 1U << 24;
constexpr uint64_t CHECKSUM_OFFSET_BASIS = 14695981039346656037ULL, CHECKSUM_PRIME = 1099511628211ULL;

void AccumulateChecksum(uint64_t& checksum, const void* data, size_t size)
{
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < size; ++i)
    {
        checksum = (checksum ^ bytes[i]) * CHECKSUM_PRIME;
    }
}

template <class T>
void HashValue(uint64_t& fingerprint, const T& value)
{
    AccumulateChecksum(fingerprint, &value, sizeof(value));
}

void HashValue(uint64_t& fingerprint, const std::string& value)
{
    HashValue(fingerprint, static_cast<uint64_t>(value.size()));
    AccumulateChecksum(fingerprint, value.data(), value.size());
}

void CheckInput(bool condition, const char* message)
{
    if (!condition)
    {
        throw InvalidArgument(message);
    }
}

uint32_t ReadCodePoint(const std::string& text, size_t& position)
{
    const auto first = static_cast<unsigned char>(text[position++]);
    if (first < 0x80)
    {
        return first;
    }
    CheckInput(first >= 0xC2 && first <= 0xF4, "Malformed UTF-8 BM25 text");
    const size_t extra = first < 0xE0 ? 1 : (first < 0xF0 ? 2 : 3);
    const uint32_t lowest[] = {0, 0x80, 0x800, 0x10000};
    uint32_t code = first & (0x7F >> (extra + 1));
    CheckInput(extra <= text.size() - position, "Truncated UTF-8 BM25 text");
    for (size_t index = 0; index < extra; ++index)
    {
        const auto continuation = static_cast<unsigned char>(text[position++]);
        CheckInput((continuation & 0xC0) == 0x80, "Malformed UTF-8 BM25 text");
        code = (code << 6) | (continuation & 0x3F);
    }
    CheckInput(code >= lowest[extra] && code <= 0x10FFFF && (code < 0xD800 || code > 0xDFFF),
               "Invalid Unicode code point in BM25 text");
    return code;
}

void AppendCodePoint(std::string& word, uint32_t code)
{
    if (code < 0x80)
    {
        word.push_back(static_cast<char>(code));
        return;
    }
    const unsigned extra = code < 0x800 ? 1 : (code < 0x10000 ? 2 : 3);
    const unsigned prefixes[] = {0, 0xC0, 0xE0, 0xF0};
    word.push_back(static_cast<char>(prefixes[extra] | (code >> (extra * 6))));
    for (unsigned index = extra; index > 0; --index)
    {
        word.push_back(static_cast<char>(0x80 | ((code >> ((index - 1) * 6)) & 0x3F)));
    }
}

bool IsHan(uint32_t code)
{
    return (code >= 0x3400 && code <= 0x4DBF) || (code >= 0x4E00 && code <= 0x9FFF) ||
           (code >= 0xF900 && code <= 0xFAFF) || (code >= 0x20000 && code <= 0x2FA1F) ||
           (code >= 0x30000 && code <= 0x323AF);
}

class Utf8Locale
{
   public:
    Utf8Locale() : value(newlocale(LC_CTYPE_MASK, "C.UTF-8", nullptr))
    {
        if (!value)
        {
            value = newlocale(LC_CTYPE_MASK, "C.utf8", nullptr);
        }
        if (!value)
        {
            throw InvalidState("A C.UTF-8 locale is required to tokenize non-ASCII BM25 text");
        }
    }

    ~Utf8Locale() { freelocale(value); }
    locale_t value;
};

template <class Consumer>
void Tokenize(const std::string& text, Consumer consume)
{
    std::string word;
    const auto flush = [&]
    {
        if (!word.empty())
        {
            consume(word);
            word.clear();
        }
    };
    for (size_t position = 0; position < text.size();)
    {
        auto code = ReadCodePoint(text, position);
        if (code < 0x80)
        {
            if (code >= 'A' && code <= 'Z')
            {
                code += 'a' - 'A';
            }
            if ((code >= 'a' && code <= 'z') || (code >= '0' && code <= '9') || code == '_')
            {
                word.push_back(static_cast<char>(code));
            }
            else
            {
                flush();
            }
        }
        else if (IsHan(code))
        {
            flush();
            AppendCodePoint(word, code);
            flush();
        }
        else
        {
            static const Utf8Locale locale;
            if (iswalnum_l(code, locale.value))
            {
                AppendCodePoint(word, towlower_l(code, locale.value));
            }
            else
            {
                flush();
            }
        }
    }
    flush();
}
}  // namespace

Corpus Corpus::Build(const std::vector<faiss::ascend::Bm25Document>& documents)
{
    Corpus corpus;
    corpus.AppendRaw(documents);
    CheckInput(corpus.PostingCount() != 0, "The BM25 corpus must contain at least one indexed term");
    return corpus;
}

Corpus Corpus::Append(const std::vector<faiss::ascend::Bm25Document>& documents) const
{
    Corpus pending = *this;
    pending.AppendRaw(documents);
    if (pending.DocumentCount() != DocumentCount())
    {
        pending.persistedIndex_.reset();
    }
    return pending;
}

void Corpus::AppendRaw(const std::vector<faiss::ascend::Bm25Document>& documents)
{
    for (const auto& document : documents) AddText(document.id, document.text);
}

template <typename Text>
void Corpus::AddText(int64_t id, Text&& text)
{
    CheckInput(id >= 0, "BM25 document IDs must be nonnegative");
    const auto existing = documentPositions_.find(id);
    if (existing != documentPositions_.end())
    {
        CheckInput(documents_[existing->second]->text == text, "A BM25 document ID already has different text");
        return;
    }
    Document encoded{id, std::forward<Text>(text), {}, 0};
    std::unordered_map<int32_t, uint32_t> counts;
    Tokenize(encoded.text,
             [&](const std::string& word)
             {
                 auto& frequency = counts[AddWord(word)];
                 CheckInput(frequency < MAX_TERM_FREQUENCY, "BM25 term frequency exceeds the FP32 limit");
                 ++frequency;
                 ++encoded.length;
             });
    encoded.terms.assign(counts.begin(), counts.end());
    std::sort(encoded.terms.begin(), encoded.terms.end());
    AddDocument(std::move(encoded));
}

Corpus Corpus::BuildFiles(const faiss::ascend::Bm25FileCorpus& files, const faiss::ascend::Bm25Config& config)
{
    if (files.documents.size() > config.maxDocuments)
    {
        std::unordered_set<int64_t> ids;
        for (const auto& document : files.documents)
        {
            ids.insert(document.id);
            CheckArgument(ids.size() <= config.maxDocuments, "Managed BM25 document capacity exceeded");
        }
    }
    Corpus corpus;
    for (const auto& document : files.documents)
    {
        CheckArgument(document.id >= 0 && !document.path.empty() && document.path.find('\0') == std::string::npos,
                      "Invalid uploaded BM25 document");
        const int fd = open(document.path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0)
        {
            throw std::runtime_error("Cannot open uploaded BM25 document: " + document.path);
        }
        std::unique_ptr<std::FILE, int (*)(std::FILE*)> input(fdopen(fd, "rb"), &std::fclose);
        if (!input)
        {
            close(fd);
            throw std::runtime_error("Cannot create stream for uploaded BM25 document: " + document.path);
        }
        struct stat info
        {
        };
        Check(fstat(fd, &info) == 0, "Cannot inspect uploaded BM25 document: " + document.path);
        CheckArgument(S_ISREG(info.st_mode) && info.st_size >= 0, "Uploaded BM25 documents must be regular files");
        std::string text(CheckedByteSize(static_cast<uint64_t>(info.st_size), 1), '\0');
        Check((text.empty() || std::fread(&text[0], 1, text.size(), input.get()) == text.size()) &&
                  std::fgetc(input.get()) == EOF && !std::ferror(input.get()),
              "Cannot read uploaded BM25 document: " + document.path);
        corpus.AddText(document.id, std::move(text));
        CheckArgument(corpus.VocabularySize() <= config.maxVocabulary && corpus.PostingCount() <= config.maxPostings,
                      "Managed BM25 corpus capacity exceeded");
    }
    CheckInput(corpus.PostingCount() != 0, "The BM25 corpus must contain at least one indexed term");
    return corpus;
}

int32_t Corpus::AddWord(const std::string& word)
{
    const auto existing = wordIds_.find(word);
    if (existing != wordIds_.end())
    {
        return existing->second;
    }
    CheckInput(vocabulary_.size() < INT32_MAX - 1, "BM25 vocabulary capacity exceeded");
    const auto wordId = static_cast<int32_t>(vocabulary_.size());
    wordIds_.emplace(word, wordId);
    vocabulary_.push_back(word);
    auto fingerprint = vocabularyFingerprints_.empty() ? CHECKSUM_OFFSET_BASIS : vocabularyFingerprints_.back();
    HashValue(fingerprint, word);
    vocabularyFingerprints_.push_back(fingerprint);
    documentFrequencies_.push_back(0);
    return wordId;
}

void Corpus::AddDocument(Document document)
{
    CheckInput(documents_.size() < INT32_MAX && document.terms.size() <= INT32_MAX - postingCount_,
               "BM25 document or posting capacity exceeded");
    CheckInput(document.length <= UINT64_MAX - totalLength_, "BM25 document length capacity exceeded");
    CheckInput(documentPositions_.emplace(document.id, documents_.size()).second, "Duplicate stored BM25 document ID");
    auto fingerprint = documents_.empty() ? CHECKSUM_OFFSET_BASIS : documents_.back()->prefixFingerprint;
    HashValue(fingerprint, document.id);
    HashValue(fingerprint, document.text);
    HashValue(fingerprint, static_cast<uint64_t>(document.terms.size()));
    for (const auto& term : document.terms)
    {
        ++documentFrequencies_[term.first];
        HashValue(fingerprint, term.first);
        HashValue(fingerprint, term.second);
    }
    document.prefixFingerprint = fingerprint;
    postingCount_ += document.terms.size();
    totalLength_ += document.length;
    documents_.push_back(std::make_shared<const Document>(std::move(document)));
}

uint64_t Corpus::PrefixFingerprint(size_t documentCount, size_t vocabularySize) const
{
    // Content in append order is stable when compaction replaces a snapshot file.
    auto fingerprint = documentCount == 0 ? CHECKSUM_OFFSET_BASIS : documents_[documentCount - 1]->prefixFingerprint;
    HashValue(fingerprint, vocabularySize == 0 ? CHECKSUM_OFFSET_BASIS : vocabularyFingerprints_[vocabularySize - 1]);
    return fingerprint;
}

std::vector<float> Corpus::BuildNorms(size_t begin, size_t end) const
{
    CheckInput(begin <= end && end <= DocumentCount() && totalLength_ != 0, "Invalid BM25 document range");
    const auto averageLength = static_cast<double>(totalLength_) / static_cast<double>(DocumentCount());
    std::vector<float> norms;
    norms.reserve(end - begin);
    for (size_t document = begin; document < end; ++document)
    {
        norms.push_back(Norm(document, averageLength));
    }
    return norms;
}

std::vector<float> Corpus::BuildIdfs(size_t vocabularySize) const
{
    CheckInput(vocabularySize <= VocabularySize(), "Invalid BM25 vocabulary range");
    std::vector<float> idfs;
    idfs.reserve(vocabularySize);
    for (size_t word = 0; word < vocabularySize; ++word)
    {
        idfs.push_back(TermIdf(word));
    }
    return idfs;
}

float Corpus::Norm(size_t position, double avgLength) const
{
    return static_cast<float>(bm25large::BM25_K1 * (1 - BM25_B + BM25_B * documents_[position]->length / avgLength));
}

float Corpus::TermIdf(size_t term) const
{
    const auto frequency = documentFrequencies_[term];
    return static_cast<float>(std::log1p((DocumentCount() - frequency + IDF_SMOOTHING) / (frequency + IDF_SMOOTHING)));
}

// Use query and candidate ordinals as local IDs to preserve order and repetitions.
Index Corpus::Candidates(const std::vector<int64_t>& ids, const std::vector<int32_t>& terms) const
{
    CheckArgument(ids.size() <= faiss::ascend::AscendIndexBm25::MaxScoredCandidates &&
                      terms.size() <= bm25large::MAX_QUERY_WORDS_PER_QUERY && totalLength_ > 0,
                  "Invalid BM25 candidate dimensions");
    const double average = static_cast<double>(totalLength_) / DocumentCount();
    std::vector<float> norms, tf, weights(std::max<size_t>(1, terms.size()));  // Index requires at least one IDF.
    std::vector<int32_t> docs;
    std::vector<int64_t> offsets(weights.size() + 1);
    std::vector<const Document*> selected;
    for (const auto id : ids)
    {
        const auto it = documentPositions_.find(id);
        CheckArgument(it != documentPositions_.end(), "Unknown BM25 candidate ID");
        selected.push_back(documents_[it->second].get());
        norms.push_back(Norm(it->second, average));
    }
    for (size_t t = 0; t < terms.size(); ++t)
    {
        const auto term = terms[t];
        CheckArgument(term >= 0 && static_cast<size_t>(term) < VocabularySize(), "Bad candidate term");
        weights[t] = TermIdf(term);
        for (size_t i = 0; i < selected.size(); ++i)
        {
            const auto& words = selected[i]->terms;
            const auto it = std::lower_bound(words.begin(), words.end(), std::make_pair(term, uint32_t{0}));
            if (it == words.end() || it->first != term) continue;
            docs.push_back(static_cast<int32_t>(i));
            tf.push_back(static_cast<float>(it->second));
        }
        offsets[t + 1] = docs.size();
    }
    return Index(std::move(offsets), std::move(docs), std::move(tf), std::move(norms), std::move(weights));
}

Index Corpus::BuildIndex(size_t begin, size_t end) const
{
    CheckInput(begin < end && end <= DocumentCount(), "Invalid BM25 posting range");
    std::vector<int64_t> offsets(VocabularySize() + 1, 0);
    for (size_t document = begin; document < end; ++document)
    {
        for (const auto& term : documents_[document]->terms)
        {
            ++offsets[static_cast<size_t>(term.first) + 1];
        }
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    std::vector<int64_t> cursors(offsets.begin(), offsets.end() - 1);
    std::vector<int32_t> postings(offsets.back());
    std::vector<float> frequencies(offsets.back());
    for (size_t document = begin; document < end; ++document)
    {
        for (const auto& term : documents_[document]->terms)
        {
            const auto position = cursors[term.first]++;
            postings[position] = static_cast<int32_t>(document - begin);
            frequencies[position] = static_cast<float>(term.second);
        }
    }
    return Index(std::move(offsets), std::move(postings), std::move(frequencies), BuildNorms(begin, end),
                 BuildIdfs(VocabularySize()));
}

Index Corpus::TakeSnapshotIndex()
{
    Check(persistedIndex_ != nullptr, "No restored BM25 snapshot index");
    auto restored = std::move(persistedIndex_);
    if (restored.unique())
    {
        return std::move(*restored);
    }
    return *restored;
}

bm25search::Queries Corpus::Encode(const std::vector<std::string>& queries) const
{
    bm25search::Queries encoded;
    encoded.reserve(queries.size());
    for (const auto& query : queries)
    {
        std::vector<int32_t> words;
        Tokenize(query,
                 [&](const std::string& word)
                 {
                     const auto term = wordIds_.find(word);
                     if (term != wordIds_.end())
                     {
                         CheckInput(words.size() < bm25large::MAX_QUERY_WORDS_PER_QUERY, "Too many query terms");
                         words.push_back(term->second);
                     }
                 });
        encoded.push_back(std::move(words));
    }
    return encoded;
}

namespace
{
// Snapshot names carry the length of the committed prefix. A batch name carries the prefix length before the batch.
constexpr char SNAPSHOT_PREFIX[] = "snapshot.";
constexpr char BATCH_PREFIX[] = "batch.";
constexpr char FILE_SUFFIX[] = ".bin";
using FileMagic = std::array<char, 8>;
constexpr FileMagic SNAPSHOT_MAGIC{'B', 'M', '2', '5', 'S', 'N', 'P', '2'};
constexpr FileMagic BATCH_MAGIC{'B', 'M', '2', '5', 'A', 'D', 'D', '2'};
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "BM25 persistence requires little-endian storage");
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "BM25 persistence requires IEEE FP32");

void CheckStorage(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

void CheckSystem(bool condition, const char* operation, const char* path = nullptr)
{
    if (!condition)
    {
        const auto error = errno;
        std::string message(operation);
        if (path != nullptr)
        {
            message.append(" ").append(path);
        }
        throw std::runtime_error(message + ": " + std::strerror(error));
    }
}

class FileDescriptor
{
   public:
    FileDescriptor(int descriptor, const char* operation) : descriptor_(descriptor)
    {
        CheckSystem(descriptor >= 0, operation);
    }
    ~FileDescriptor()
    {
        if (descriptor_ >= 0)
        {
            ::close(descriptor_);
        }
    }
    FileDescriptor(const FileDescriptor&) = delete;
    FileDescriptor& operator=(const FileDescriptor&) = delete;
    int Get() const { return descriptor_; }
    int Release() { return std::exchange(descriptor_, -1); }

   private:
    int descriptor_;
};

bool Sync(int descriptor)
{
    int status;
    do
    {
        status = fsync(descriptor);
    } while (status < 0 && errno == EINTR);
    return status == 0;
}

class BinaryFile
{
   public:
    explicit BinaryFile(FileDescriptor& descriptor, const char* mode) : file_(fdopen(descriptor.Get(), mode))
    {
        CheckSystem(file_ != nullptr, "Open BM25 data stream");
        descriptor.Release();
    }
    ~BinaryFile() { fclose(file_); }
    BinaryFile(const BinaryFile&) = delete;
    BinaryFile& operator=(const BinaryFile&) = delete;

    void WriteBytes(const void* data, size_t size)
    {
        if (size != 0)
        {
            CheckSystem(fwrite(data, 1, size, file_) == size, "Write BM25 data");
            AccumulateChecksum(checksum_, data, size);
        }
    }

    template <class T>
    void Write(const T& value)
    {
        WriteBytes(&value, sizeof(value));
    }

    template <class T>
    void WriteArray(const std::vector<T>& values)
    {
        WriteBytes(values.data(), CheckedByteSize(values.size(), sizeof(T)));
    }

    void WriteString(const std::string& value)
    {
        Write<uint64_t>(value.size());
        WriteBytes(value.data(), value.size());
    }

    void FinishWrite()
    {
        CheckSystem(fwrite(&checksum_, sizeof(checksum_), 1, file_) == 1 && fflush(file_) == 0, "Flush BM25 data");
        CheckSystem(Sync(fileno(file_)), "Sync BM25 data");
    }

    void PrepareRead()
    {
        struct stat properties
        {
        };
        CheckSystem(fstat(fileno(file_), &properties) == 0, "Read BM25 data attributes");
        CheckStorage(S_ISREG(properties.st_mode) && properties.st_size >= static_cast<off_t>(sizeof(checksum_)),
                     "Invalid BM25 data file");
        remaining_ = static_cast<uint64_t>(properties.st_size) - sizeof(checksum_);
    }

    void RequireBytes(uint64_t size) const { CheckStorage(size <= remaining_, "Truncated BM25 data file"); }

    void ReadBytes(void* data, size_t size)
    {
        RequireBytes(size);
        if (size != 0)
        {
            CheckStorage(fread(data, 1, size, file_) == size, "Read BM25 data");
            AccumulateChecksum(checksum_, data, size);
            remaining_ -= size;
        }
    }

    template <class T>
    T Read()
    {
        T value{};
        ReadBytes(&value, sizeof(value));
        return value;
    }

    template <class T>
    std::vector<T> ReadArray(size_t count)
    {
        const auto bytes = CheckedByteSize(count, sizeof(T));
        RequireBytes(bytes);
        std::vector<T> values(count);
        ReadBytes(values.data(), bytes);
        return values;
    }

    std::string ReadString()
    {
        const auto bytes = CheckedByteSize(Read<uint64_t>(), 1);
        RequireBytes(bytes);
        std::string value(bytes, '\0');
        if (!value.empty())
        {
            ReadBytes(&value[0], bytes);
        }
        return value;
    }

    void FinishRead()
    {
        uint64_t storedChecksum = 0;
        CheckStorage(remaining_ == 0 && fread(&storedChecksum, sizeof(storedChecksum), 1, file_) == 1 &&
                         storedChecksum == checksum_,
                     "Invalid BM25 data checksum");
    }

   private:
    FILE* file_;
    uint64_t remaining_ = 0;
    uint64_t checksum_ = CHECKSUM_OFFSET_BASIS;
};

std::string FileName(const char* prefix, size_t documentCount)
{
    return prefix + std::to_string(documentCount) + FILE_SUFFIX;
}

struct StoredFiles
{
    std::map<size_t, std::string> snapshots;
    std::map<size_t, std::string> batches;
    std::vector<std::string> temporary;
};

void CollectFile(std::map<size_t, std::string>& records, const char* name, const char* prefix)
{
    constexpr size_t suffixSize = sizeof(FILE_SUFFIX) - 1;
    constexpr size_t maxCount = INT32_MAX;
    constexpr const char* error = "Invalid BM25 data file name";
    const auto nameSize = std::strlen(name);
    const auto prefixSize = std::strlen(prefix);
    if (nameSize <= prefixSize + suffixSize || std::strncmp(name, prefix, prefixSize) != 0 ||
        std::strcmp(name + nameSize - suffixSize, FILE_SUFFIX) != 0)
    {
        return;
    }
    const auto* begin = name + prefixSize;
    const auto* end = name + nameSize - suffixSize;
    CheckStorage(*begin != '0' || end - begin == 1, error);
    size_t count = 0;
    for (auto* digit = begin; digit != end; ++digit)
    {
        CheckStorage(*digit >= '0' && *digit <= '9', error);
        const auto number = static_cast<size_t>(*digit - '0');
        CheckStorage(count <= (maxCount - number) / 10, error);
        count = count * 10 + number;
    }
    records.emplace(count, name);
}

bool IsTemporaryFile(const char* name, const char* prefix)
{
    constexpr char suffix[] = ".bin.tmp";
    constexpr size_t suffixSize = sizeof(suffix) - 1;
    const auto nameSize = std::strlen(name);
    const auto prefixSize = std::strlen(prefix);
    const auto digitsBegin = prefixSize + 1;
    if (nameSize <= digitsBegin + suffixSize || name[0] != '.' || std::strncmp(name + 1, prefix, prefixSize) != 0 ||
        std::strcmp(name + nameSize - suffixSize, suffix) != 0)
    {
        return false;
    }
    return std::all_of(name + digitsBegin, name + nameSize - suffixSize,
                       [](char digit) { return digit >= '0' && digit <= '9'; });
}

struct CloseDirectory
{
    void operator()(DIR* directory) const { closedir(directory); }
};

StoredFiles ListFiles(int directoryFd, bool includeTemporary = false)
{
    FileDescriptor descriptor(openat(directoryFd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC),
                              "Open BM25 index directory");
    std::unique_ptr<DIR, CloseDirectory> directory(fdopendir(descriptor.Get()));
    CheckSystem(directory != nullptr, "Read BM25 index directory");
    descriptor.Release();
    StoredFiles files;
    for (;;)
    {
        errno = 0;
        const auto* entry = readdir(directory.get());
        if (entry == nullptr)
        {
            CheckSystem(errno == 0, "Read BM25 index directory entries");
            return files;
        }
        CollectFile(files.snapshots, entry->d_name, SNAPSHOT_PREFIX);
        CollectFile(files.batches, entry->d_name, BATCH_PREFIX);
        if (includeTemporary &&
            (IsTemporaryFile(entry->d_name, SNAPSHOT_PREFIX) || IsTemporaryFile(entry->d_name, BATCH_PREFIX)))
        {
            files.temporary.emplace_back(entry->d_name);
        }
    }
}

std::string AbsoluteDirectory(const std::string& directory)
{
    if (directory.front() == '/')
    {
        return directory;
    }
    std::string path(256, '\0');
    while (getcwd(&path[0], path.size()) == nullptr)
    {
        CheckSystem(errno == ERANGE, "Read current directory for BM25 index", directory.c_str());
        path.resize(path.size() * 2);
    }
    path.resize(std::strlen(path.c_str()));
    if (path.back() != '/')
    {
        path += '/';
    }
    return path + directory;
}

std::string ParentDirectory(const std::string& path)
{
    const auto end = path.find_last_not_of('/');
    if (end == std::string::npos)
    {
        return "/";
    }
    if (end + 1 != path.size())
    {
        return path.substr(0, end + 1);
    }
    const auto parentEnd = path.find_last_not_of('/', path.rfind('/'));
    return path.substr(0, parentEnd == std::string::npos ? 1 : parentEnd + 1);
}

bool DirectoryExists(const std::string& path)
{
    struct stat attributes
    {
    };
    if (stat(path.c_str(), &attributes) == 0)
    {
        if (!S_ISDIR(attributes.st_mode))
        {
            throw std::runtime_error("BM25 index path is not a directory: " + path);
        }
        return true;
    }
    CheckSystem(errno == ENOENT, "Inspect BM25 index directory", path.c_str());
    return false;
}

void EnsureDirectory(const std::string& directory)
{
    std::vector<std::string> newDirectories;
    // Keep dot and dot-dot components intact so the filesystem resolves them after any symlinks.
    for (auto path = AbsoluteDirectory(directory); !DirectoryExists(path);)
    {
        newDirectories.push_back(path);
        auto parent = ParentDirectory(path);
        CheckStorage(parent != path, "Missing BM25 index directory root");
        path = std::move(parent);
    }
    for (auto path = newDirectories.rbegin(); path != newDirectories.rend(); ++path)
    {
        // The trailing-slash path can repeat the directory just created. It still needs its parent sync below.
        if (path != newDirectories.rbegin() && path->back() == '/')
        {
            continue;
        }
        if (mkdir(path->c_str(), 0777) != 0)
        {
            CheckSystem(errno == EEXIST && DirectoryExists(*path), "Create BM25 index directory", path->c_str());
        }
    }
    for (const auto& path : newDirectories)
    {
        FileDescriptor parent(open(ParentDirectory(path).c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC),
                              "Open parent of BM25 index directory");
        CheckSystem(Sync(parent.Get()), "Sync parent of BM25 index directory");
    }
}

std::string TemporaryName(const std::string& name) { return "." + name + ".tmp"; }

template <class Write>
void StageFile(int directoryFd, const std::string& temporary, Write write)
{
    CheckSystem(unlinkat(directoryFd, temporary.c_str(), 0) == 0 || errno == ENOENT, "Remove partial BM25 data file");
    FileDescriptor descriptor(openat(directoryFd, temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600),
                              "Create BM25 data file");
    BinaryFile file(descriptor, "wb");
    write(file);
    file.FinishWrite();
}

void CommitFile(int directoryFd, const std::string& temporary, const std::string& name, bool& publicationUncertain)
{
    CheckSystem(linkat(directoryFd, temporary.c_str(), directoryFd, name.c_str(), 0) == 0, "Publish BM25 data file");
    unlinkat(directoryFd, temporary.c_str(), 0);
    if (!Sync(directoryFd))
    {
        const auto syncError = errno;
        if (unlinkat(directoryFd, name.c_str(), 0) != 0 || !Sync(directoryFd))
        {
            publicationUncertain = true;
            CheckStorage(false, "BM25 publication is uncertain. Reopen the index before writing again");
        }
        errno = syncError;
        CheckSystem(false, "Sync published BM25 file");
    }
}

template <class Write>
void PublishFile(int directoryFd, const std::string& name, bool& publicationUncertain, Write write)
{
    const auto temporary = TemporaryName(name);
    try
    {
        StageFile(directoryFd, temporary, write);
        CommitFile(directoryFd, temporary, name, publicationUncertain);
    }
    catch (...)
    {
        unlinkat(directoryFd, temporary.c_str(), 0);
        throw;
    }
    unlinkat(directoryFd, temporary.c_str(), 0);
}

Index ReadIndex(BinaryFile& file, size_t documentCount, size_t vocabularySize, size_t postingCount)
{
    auto offsets = file.ReadArray<int64_t>(vocabularySize + 1);
    auto docs = file.ReadArray<int32_t>(postingCount);
    auto tf = file.ReadArray<float>(postingCount);
    auto norms = file.ReadArray<float>(documentCount);
    auto idfs = file.ReadArray<float>(vocabularySize);
    file.FinishRead();
    return Index(std::move(offsets), std::move(docs), std::move(tf), std::move(norms), std::move(idfs));
}

faiss::ascend::Bm25Config ReadConfig(BinaryFile& file)
{
    faiss::ascend::Bm25Config config;
    config.deviceId = file.Read<int32_t>();
    config.queryCount = file.Read<uint64_t>();
    config.maxQueryWords = file.Read<uint64_t>();
    config.topK = file.Read<uint64_t>();
    config.maxDocuments = file.Read<uint64_t>();
    config.maxVocabulary = file.Read<uint64_t>();
    config.maxPostings = file.Read<uint64_t>();
    config.compactionThreshold = file.Read<uint64_t>();
    CheckStorage(config.deviceId >= 0, "Invalid BM25 snapshot device ID");
    return config;
}

void WriteConfig(BinaryFile& file, const faiss::ascend::Bm25Config& config)
{
    file.Write<int32_t>(config.deviceId);
    file.Write(config.queryCount);
    file.Write(config.maxQueryWords);
    file.Write(config.topK);
    file.Write(config.maxDocuments);
    file.Write(config.maxVocabulary);
    file.Write(config.maxPostings);
    file.Write(config.compactionThreshold);
}
}  // namespace

CorpusStore::CorpusStore(const std::string& directory, bool create)
{
    CheckInput(!directory.empty() && directory.find('\0') == std::string::npos, "Invalid BM25 index directory");
    if (create)
    {
        EnsureDirectory(directory);
    }
    FileDescriptor descriptor(open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC), "Open BM25 index directory");
    int lockStatus;
    do
    {
        lockStatus = flock(descriptor.Get(), LOCK_EX | LOCK_NB);
    } while (lockStatus < 0 && errno == EINTR);
    CheckSystem(lockStatus == 0, "Lock BM25 index directory");
    const auto files = ListFiles(descriptor.Get(), true);
    if (create)
    {
        CheckInput(files.snapshots.empty() && files.batches.empty(), "The BM25 index directory already has data");
    }
    else
    {
        CheckInput(!files.snapshots.empty(), "The BM25 index directory has no snapshot");
    }
    for (const auto& temporary : files.temporary)
    {
        unlinkat(descriptor.Get(), temporary.c_str(), 0);
    }
    directoryFd_ = descriptor.Release();
}

CorpusStore::~CorpusStore() { ::close(directoryFd_); }

std::pair<Corpus, size_t> CorpusStore::Load(faiss::ascend::Bm25Config* config) const
{
    const auto files = ListFiles(directoryFd_);
    CheckStorage(!files.snapshots.empty(), "Missing BM25 index snapshot");
    const auto baseCount = files.snapshots.rbegin()->first;
    faiss::ascend::Bm25Config savedConfig;
    auto corpus = LoadSnapshot(baseCount, savedConfig);
    for (auto batch = files.batches.lower_bound(baseCount); batch != files.batches.end(); ++batch)
    {
        CheckStorage(batch->first == corpus.DocumentCount(), "Gap between committed BM25 batches");
        ReplayBatch(corpus, batch->first);
    }
    if (config)
    {
        config->deviceId = savedConfig.deviceId;
        config->queryCount = savedConfig.queryCount;
        config->maxQueryWords = savedConfig.maxQueryWords;
        config->topK = savedConfig.topK;
        config->maxDocuments = savedConfig.maxDocuments;
        config->maxVocabulary = savedConfig.maxVocabulary;
        config->maxPostings = savedConfig.maxPostings;
        config->compactionThreshold = savedConfig.compactionThreshold;
    }
    return {std::move(corpus), baseCount};
}

Corpus CorpusStore::LoadSnapshot(size_t documentCount, faiss::ascend::Bm25Config& savedConfig) const
{
    const auto name = FileName(SNAPSHOT_PREFIX, documentCount);
    FileDescriptor descriptor(openat(directoryFd_, name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK),
                              "Open BM25 snapshot");
    BinaryFile file(descriptor, "rb");
    file.PrepareRead();
    CheckStorage(file.Read<FileMagic>() == SNAPSHOT_MAGIC, "Unsupported BM25 snapshot format");
    CheckStorage(file.Read<uint64_t>() == documentCount && documentCount != 0, "Invalid BM25 snapshot document count");
    const auto vocabularySize = file.Read<uint64_t>();
    const auto postingCount = file.Read<uint64_t>();
    CheckStorage(vocabularySize != 0 && vocabularySize < INT32_MAX && postingCount != 0 && postingCount <= INT32_MAX,
                 "Invalid BM25 snapshot dimensions");
    savedConfig = ReadConfig(file);
    file.RequireBytes(vocabularySize * sizeof(uint64_t) + documentCount * 3 * sizeof(uint64_t));

    Corpus corpus;
    for (size_t wordId = 0; wordId < vocabularySize; ++wordId)
    {
        const auto word = file.ReadString();
        CheckStorage(!word.empty() && corpus.AddWord(word) == static_cast<int32_t>(wordId),
                     "Duplicate or empty BM25 snapshot term");
    }
    std::vector<Corpus::Document> documents(documentCount);
    for (auto& document : documents)
    {
        document.id = file.Read<int64_t>();
        document.text = file.ReadString();
        document.length = file.Read<uint64_t>();
        CheckStorage(document.id >= 0, "Invalid BM25 snapshot document ID");
    }
    auto index = ReadIndex(file, documentCount, vocabularySize, postingCount);
    std::vector<uint64_t> lengths(documentCount, 0);
    for (size_t wordId = 0; wordId < vocabularySize; ++wordId)
    {
        for (auto position = index.offsets[wordId]; position < index.offsets[wordId + 1]; ++position)
        {
            const auto document = index.docs[position];
            const auto frequency = static_cast<uint32_t>(index.tf[position]);
            documents[document].terms.emplace_back(static_cast<int32_t>(wordId), frequency);
            lengths[document] += frequency;
        }
    }
    for (size_t position = 0; position < documents.size(); ++position)
    {
        CheckStorage(lengths[position] == documents[position].length, "Invalid BM25 snapshot document length");
        corpus.AddDocument(std::move(documents[position]));
    }
    corpus.persistedIndex_ = std::make_shared<Index>(std::move(index));
    return corpus;
}

void CorpusStore::ReplayBatch(Corpus& corpus, size_t begin) const
{
    const auto name = FileName(BATCH_PREFIX, begin);
    FileDescriptor descriptor(openat(directoryFd_, name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK),
                              "Open committed BM25 batch");
    BinaryFile file(descriptor, "rb");
    file.PrepareRead();
    CheckStorage(file.Read<FileMagic>() == BATCH_MAGIC, "Unsupported BM25 batch format");
    CheckStorage(file.Read<uint64_t>() == begin, "Invalid committed BM25 batch position");
    const auto documentCount = file.Read<uint64_t>();
    const auto oldVocabularySize = file.Read<uint64_t>();
    const auto newWords = file.Read<uint64_t>();
    CheckStorage(documentCount > 0 && documentCount <= INT32_MAX - begin &&
                     oldVocabularySize == corpus.VocabularySize() && newWords < INT32_MAX - oldVocabularySize,
                 "Invalid committed BM25 batch dimensions");
    CheckStorage(file.Read<uint64_t>() == corpus.PrefixFingerprint(begin, oldVocabularySize),
                 "Committed BM25 batch belongs to a different corpus prefix");
    for (size_t wordId = oldVocabularySize; wordId < oldVocabularySize + newWords; ++wordId)
    {
        const auto word = file.ReadString();
        CheckStorage(!word.empty() && corpus.AddWord(word) == static_cast<int32_t>(wordId),
                     "Duplicate or empty committed BM25 term");
    }
    for (size_t position = 0; position < documentCount; ++position)
    {
        Corpus::Document document{file.Read<int64_t>(), file.ReadString(), {}, file.Read<uint64_t>()};
        CheckStorage(document.id >= 0, "Invalid committed BM25 document ID");
        const auto termCount = file.Read<uint64_t>();
        CheckStorage(termCount <= corpus.VocabularySize(), "Invalid committed BM25 document term count");
        file.RequireBytes(termCount * (sizeof(int32_t) + sizeof(uint32_t)));
        document.terms.reserve(termCount);
        uint64_t length = 0;
        int32_t previousWordId = -1;
        for (size_t term = 0; term < termCount; ++term)
        {
            const auto wordId = file.Read<int32_t>();
            const auto frequency = file.Read<uint32_t>();
            CheckStorage(wordId > previousWordId && static_cast<size_t>(wordId) < corpus.VocabularySize() &&
                             frequency > 0 && frequency <= MAX_TERM_FREQUENCY,
                         "Invalid committed BM25 term frequency");
            document.terms.emplace_back(wordId, frequency);
            previousWordId = wordId;
            length += frequency;
        }
        CheckStorage(length == document.length, "Invalid committed BM25 document length");
        corpus.AddDocument(std::move(document));
    }
    file.FinishRead();
}

void CorpusStore::SaveSnapshot(const Corpus& corpus, const Index* index, const faiss::ascend::Bm25Config& config) const
{
    auto snapshot = StageSnapshot(corpus, index, config);
    PublishSnapshot(std::move(snapshot));
}

CorpusStore::PendingSnapshot::PendingSnapshot(int directoryFd, std::string finalName,
                                              std::vector<std::string> obsoleteFiles)
    : directoryFd_(directoryFd),
      finalName_(std::move(finalName)),
      temporaryName_(TemporaryName(finalName_)),
      obsoleteFiles_(std::move(obsoleteFiles))
{
}

CorpusStore::PendingSnapshot::PendingSnapshot(PendingSnapshot&& other) noexcept
    : directoryFd_(std::exchange(other.directoryFd_, -1)),
      finalName_(std::move(other.finalName_)),
      temporaryName_(std::move(other.temporaryName_)),
      obsoleteFiles_(std::move(other.obsoleteFiles_)),
      published_(other.published_)
{
}

CorpusStore::PendingSnapshot::~PendingSnapshot()
{
    if (directoryFd_ == -1)
    {
        return;
    }
    unlinkat(directoryFd_, temporaryName_.c_str(), 0);
    if (published_)
    {
        // The new snapshot is durable. Failure to remove old files does not affect recovery.
        for (const auto& name : obsoleteFiles_)
        {
            unlinkat(directoryFd_, name.c_str(), 0);
        }
    }
}

CorpusStore::PendingSnapshot CorpusStore::StageSnapshot(const Corpus& corpus, const Index* index,
                                                        const faiss::ascend::Bm25Config& config) const
{
    const auto documentCount = corpus.DocumentCount();
    auto files = ListFiles(directoryFd_);
    CheckStorage(files.snapshots.empty() || files.snapshots.rbegin()->first < documentCount,
                 "BM25 snapshot is already current");
    const auto builtIndex = index == nullptr ? std::make_unique<Index>(corpus.BuildIndex(0, documentCount)) : nullptr;
    const auto& snapshot = index == nullptr ? *builtIndex : *index;
    CheckStorage(snapshot.norm.size() == documentCount && snapshot.idf.size() == corpus.VocabularySize() &&
                     snapshot.offsets.size() == snapshot.idf.size() + 1 &&
                     snapshot.docs.size() == corpus.PostingCount() && snapshot.tf.size() == snapshot.docs.size(),
                 "BM25 snapshot statistics do not match the corpus");
    std::vector<std::string> obsoleteFiles;
    for (auto& entry : files.snapshots)
    {
        obsoleteFiles.push_back(std::move(entry.second));
    }
    for (auto batch = files.batches.begin(); batch != files.batches.lower_bound(documentCount); ++batch)
    {
        obsoleteFiles.push_back(std::move(batch->second));
    }
    PendingSnapshot pending(directoryFd_, FileName(SNAPSHOT_PREFIX, documentCount), std::move(obsoleteFiles));
    StageFile(directoryFd_, pending.temporaryName_,
              [&](BinaryFile& file)
              {
                  file.Write(SNAPSHOT_MAGIC);
                  file.Write<uint64_t>(documentCount);
                  file.Write<uint64_t>(corpus.VocabularySize());
                  file.Write<uint64_t>(corpus.PostingCount());
                  WriteConfig(file, config);
                  for (const auto& word : corpus.vocabulary_)
                  {
                      file.WriteString(word);
                  }
                  for (const auto& document : corpus.documents_)
                  {
                      file.Write(document->id);
                      file.WriteString(document->text);
                      file.Write(document->length);
                  }
                  file.WriteArray(snapshot.offsets);
                  file.WriteArray(snapshot.docs);
                  file.WriteArray(snapshot.tf);
                  file.WriteArray(snapshot.norm);
                  file.WriteArray(snapshot.idf);
              });
    return pending;
}

void CorpusStore::PublishSnapshot(PendingSnapshot&& snapshot) const
{
    CheckStorage(!publicationUncertain_, "Reopen the BM25 index before writing again");
    CheckStorage(snapshot.directoryFd_ == directoryFd_ && !snapshot.published_, "Invalid BM25 snapshot publication");
    CommitFile(directoryFd_, snapshot.temporaryName_, snapshot.finalName_, publicationUncertain_);
    snapshot.published_ = true;
}

void CorpusStore::SaveBatch(const Corpus& corpus, size_t oldDocumentCount, size_t oldVocabularySize) const
{
    CheckStorage(!publicationUncertain_, "Reopen the BM25 index before writing again");
    CheckStorage(oldDocumentCount < corpus.DocumentCount() && oldVocabularySize <= corpus.VocabularySize(),
                 "Invalid BM25 batch commit range");
    PublishFile(directoryFd_, FileName(BATCH_PREFIX, oldDocumentCount), publicationUncertain_,
                [&](BinaryFile& file)
                {
                    file.Write(BATCH_MAGIC);
                    file.Write<uint64_t>(oldDocumentCount);
                    file.Write<uint64_t>(corpus.DocumentCount() - oldDocumentCount);
                    file.Write<uint64_t>(oldVocabularySize);
                    file.Write<uint64_t>(corpus.VocabularySize() - oldVocabularySize);
                    file.Write(corpus.PrefixFingerprint(oldDocumentCount, oldVocabularySize));
                    for (size_t word = oldVocabularySize; word < corpus.VocabularySize(); ++word)
                    {
                        file.WriteString(corpus.vocabulary_[word]);
                    }
                    for (size_t position = oldDocumentCount; position < corpus.DocumentCount(); ++position)
                    {
                        const auto& document = *corpus.documents_[position];
                        file.Write(document.id);
                        file.WriteString(document.text);
                        file.Write(document.length);
                        file.Write<uint64_t>(document.terms.size());
                        for (const auto& term : document.terms)
                        {
                            file.Write(term.first);
                            file.Write(term.second);
                        }
                    }
                });
}
}  // namespace bm25
}  // namespace ascend
