
## First, loading in all the packages we will need:
library(tidyverse)
library(lubridate)
library(topicmodels)
library(tidytext)
library(textdata)
library(tm)
library(textstem)
library(stringr)
library(wordcloud)
library(SnowballC)


## Loading in our complete data (this should be AYs 2021-2025)
all_data <- read.csv("./all_ask_us_data.csv") 

## Running a sentiment analysis
comments <- all_data %>% select(Timestamp, Topic) # isolating the timestamp and topics

comments <- comments %>%
  mutate(Timestamp = mdy_hm(Timestamp)) %>%
  mutate(time_bin = floor_date(Timestamp, "week")) # convert Timestamp to format lubridate can use and bin time by week
  

tidy_comments <- comments %>%
  group_by(time_bin) %>%
  ungroup() %>%
  unnest_tokens(word, Topic)

comments_sent <- tidy_comments %>%
  inner_join(get_sentiments("bing")) %>%
  count(time_bin, sentiment, sort = TRUE) %>%
  ungroup()

comments_wide <- comments_sent %>%
  pivot_wider(names_from = sentiment, values_from = n, values_fill = 0)

comments_wide <- comments_wide %>%
  mutate(
    total = positive + negative,
    sentiment_score = (positive - negative) / total
  )

ggplot(comments_wide, aes(x = time_bin, y = sentiment_score)) +
  geom_line(color = "gray30", alpha = .7) + 
  geom_smooth(method = "loess", se = FALSE, color = "#3b8d61ff", linewidth = .8)
  geom_hline(yintercept = 0, linetype = "dashed", color = "black") + 
  labs(title = "Ask Us Desk Interactions Weekly Relative Sentiment",
       x = " ",
       y = "Sentiment Score") +
  theme_classic() +
  theme(plot.title = element_text(hjust = 0.5))


## RUNNING OUR LDA TOPIC MODEL ##################################################################################################

# First, we prepare the data:
all_data <- all_data %>% filter(Timestamp != "") # Get rid of rows that are missing a timestamp (only 5)
# Below, we're offsetting one of the timestamps by 00:00:01 to make sure none of the rows have the same timestamp
all_data[(all_data$Timestamp == "2/6/2024 16:25:05" & all_data$Contact..Contact.Type. == "Chat"), "Timestamp"] <- "2/6/2024 16:25:06" 
## and just to be safe, checking for duplicates
groupsTime <- all_data %>% group_by(Timestamp) %>% summarize(count = n())
# If there were duplicates, there would be values in the count field of groupsTime other than 1, but everything is 1:
unique(groupsTime$count)


# Moving on, we select only the columns we need for the model: Timestamp and Topic
comments <- all_data %>% select(Timestamp, Topic)

# Load in the stop words
data("stop_words")

# Tokenize, lemmatize, remove stop words
tidy_comments <- comments %>%
  unnest_tokens(word, Topic) %>% # tokenize
  mutate(word = lemmatize_words(word)) %>% # lemmatize; we can try
  anti_join(stop_words, by = "word") # stop words

# Create our custom stop words list (you can add more!) and remove them
stops <- c("notre", "dame", "student", "library", "patron", "lose", "question", "specific", "https", "heavy", "duty", "read", 
           "page", "job", "log", "trouble", "pick", 
           "pick", "machine", "numb", "hesburgh", "information", "university", "contact")
tidy_comments <- tidy_comments %>% filter(!(word %in% stops))

# Format our data as a DocumentTermMatrix (happy to explain what this is if you'd like to know more)
dtm_comments <- tidy_comments %>%
  count(Timestamp, word) %>%
  cast_dtm(Timestamp, word, n)

# And run our model!! This may take a few moments; wait until the red stop sign disappears below
lda_comments <- LDA(dtm_comments, k = 7, control = list(seed = 500)) # Remember you can fiddle with k

## LOOKING AT THE RESULTS OF OUR LDA TOPIC MODEL ########################################################################

# Pull out the topics and assign them to the variable "topics"
topics <- tidy(lda_comments, matrix = "beta")

# Pull out just the top 10 words that make up each topic
top_terms <- topics %>%
  group_by(topic) %>%
  top_n(10, beta) %>%
  ungroup() %>%
  arrange(topic, -beta)

# Plot those top 10 terms
top_terms %>%
  mutate(term = reorder_within(term, beta, topic)) %>%
  ggplot(aes(term, beta, fill = factor(topic))) +
  geom_col(show.legend = FALSE) +
  facet_wrap(~ topic, scales = "free") +
  coord_flip() +
  scale_x_reordered()

# Create a matrix of the topics and their gammas for each comment
doc_topics <- tidy(lda_comments, matrix = "gamma")

# Only keep the top (i.e., most dominant) topic for each row of our data
top_doc_topics <- doc_topics %>%
  group_by(document) %>%
  top_n(1, gamma)

# Create a row that lists all the top 10 words for each topic, so we can see them later
top_terms_per_topic <- top_terms %>%
  group_by(topic) %>%
  summarise(top_terms = str_c(term, collapse = ", "))

# Join dominant topic with its list of top 10 words
top_doc_topics <- top_doc_topics %>%
  left_join(top_terms_per_topic, by = "topic") %>%
  rename(Timestamp = document)

# AND FINALLY, join the dominant topic with the original data, saving all this information to a csv file
with_topics <- left_join(all_data, top_doc_topics, by = "Timestamp")
write.csv(with_topics, "./all_data_with_topics.csv") # You can change where this is being saved if you want
# ^ The file created on line 93 is the same one I emailed to you at the end of our last meeting.

with_topics <- read.csv("./Statistics/all_data_with_topics.csv")

## VISUALIZING RELATIONSHIP BETWEEN DOMINANT TOPIC AND MONTH

# First, we rename topic as dominant_topic in our dataset so it's not confused with Topic from the original data
with_topics <- with_topics %>% rename("dominant_topic" = "topic")

# Next, we create new rows for the month, day, and year of each question, pulling out of the Timestamp column
with_topics <- with_topics %>% mutate(datestamp = gsub(" .*$", "", Timestamp)) %>%
  mutate(datestamp = mdy(datestamp)) %>%
  mutate(mo = month(datestamp),
         da = day(datestamp),
         ye = year(datestamp))


## Visualization Option 1: proportions

topic_trends <- with_topics %>%
  group_by(mo, dominant_topic) %>%
  summarise(count = n()) %>%
  group_by(mo) %>%
  mutate(prop = count / sum(count))

topic_trends <- topic_trends %>% filter(!is.na(dominant_topic))

ggplot(topic_trends, aes(x = mo, y = prop, fill = as.factor(dominant_topic))) +
  geom_area() +
  labs(title = "Topic Proportions Over Time",
       x = "Month", y = "Proportion",
       fill = "Topic") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))

## Visualization Option 2: heatmap
topic_heatmap <- with_topics %>%
  group_by(mo, dominant_topic) %>%
  summarise(count = n())

topic_heatmap <- topic_heatmap %>% filter(!is.na(dominant_topic))
topic_heatmap <- topic_heatmap %>% mutate(mo = as.factor(mo))

ggplot(topic_heatmap, aes(x = mo, y = as.factor(dominant_topic), fill = count)) +
  geom_tile(color = "white") +
  scale_fill_gradient(low = "wheat", high = "steelblue") +
  labs(title = "Heatmap of Topics by Month",
       x = "Month", y = "Topic",
       fill = "Count") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))


## Visualization Option 3: line chart
topic_line <- with_topics %>%
  group_by(mo, dominant_topic) %>%
  summarise(count = n(), .groups = "drop")

ggplot(topic_line, aes(x = mo, y = count, color = as.factor(dominant_topic), group = dominant_topic)) +
  geom_line() +
  geom_point() +
  labs(
    title = "Topic Frequency Over Time",
    x = "Month", y = "Count",
    color = "Topic"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))


## THAT'S ALL FOR NOW! REMEMBER TO SAVE THIS FILE BEFORE CLOSING.

comments <- all_data$Topic
comments <- Corpus(VectorSource(comments))

comments <- tm_map(comments, stripWhitespace)
comments <- tm_map(comments, tolower)
comments <- tm_map(comments, removeWords, stopwords("english"))
stops <- c("notre", "dame", "student", "library", "patron", "lose", "question", "specific", "https", "heavy", "duty", "read", 
           "page", "job", "log", "trouble", "pick", 
           "pick", "machine", "numb", "hesburgh", "information", "university", "contact", "can")
comments <- tm_map(comments, removeWords, stops)
comments <- tm_map(comments, stemDocument)
comments <- tm_map(comments, removePunctuation)

comments <- Corpus(VectorSource(comments))





wordcloud(comments, 
          scale=c(5,0.5),
          max.words=75,
          random.order=FALSE,
          rot.per=0.25,
          use.r.layout=FALSE,
          colors=brewer.pal(8, "Set1"))





#Below we are looking at the relationship between topic and year


topic_trends <- with_topics %>%
  group_by(ye, dominant_topic) %>%
  summarise(count = n()) %>%
  group_by(ye) %>%
  mutate(prop = count / sum(count))

topic_trends <- topic_trends %>% filter(!is.na(dominant_topic))

ggplot(topic_trends, aes(x = ye, y = prop, fill = as.factor(dominant_topic))) +
  geom_area() +
  labs(title = "Topic Proportions Over Time",
       x = "Year", y = "Proportion",
       fill = "Topic") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))

## Visualization Option 2: heatmap
topic_heatmap <- with_topics %>%
  group_by(ye, dominant_topic) %>%
  summarise(count = n())

topic_heatmap <- topic_heatmap %>% filter(!is.na(dominant_topic))
topic_heatmap <- topic_heatmap %>% mutate(mo = as.factor(ye))

ggplot(topic_heatmap, aes(x = ye, y = as.factor(dominant_topic), fill = count)) +
  geom_tile(color = "white") +
  scale_fill_gradient(low = "wheat", high = "steelblue") +
  labs(title = "Heatmap of Topics by Year",
       x = "Year", y = "Topic",
       fill = "Count") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))


## Visualization Option 3: line chart
topic_line <- with_topics %>%
  group_by(ye, dominant_topic) %>%
  summarise(count = n(), .groups = "drop")

ggplot(topic_line, aes(x = ye, y = count, color = as.factor(dominant_topic), group = dominant_topic)) +
  geom_line() +
  geom_point() +
  labs(
    title = "Topic Frequency Over Time",
    x = "Year", y = "Count",
    color = "Topic"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))


#Looking at time of interaction vs topic

with_topics <- with_topics %>% rename("interaction_time" = "Time..Total.Interaction.Time.")
topic_trends <- with_topics %>%
  group_by(interaction_time, dominant_topic) %>%
  summarise(count = n()) %>%
  group_by(interaction_time) %>%
  mutate(prop = count / sum(count))

topic_trends <- topic_trends %>% filter(!is.na(dominant_topic))
topic_trends <- topic_trends %>% mutate (interaction_time = as.factor(interaction_time))

ggplot(topic_trends, aes(x = interaction_time, y = prop, fill = as.factor(dominant_topic))) +
  geom_area() +
  labs(title = "Topic Proportions Over Interaction Time",
       x = "interaction_time", y = "Proportion",
       fill = "Topic") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))

## Visualization Option 2: heatmap
topic_heatmap <- with_topics %>%
  group_by(interaction_time, dominant_topic) %>%
  summarise(count = n())

topic_heatmap <- topic_heatmap %>% filter(!is.na(dominant_topic))
topic_heatmap <- topic_heatmap %>% mutate(mo = as.factor(mo))

ggplot(topic_heatmap, aes(x = interaction_time, y = as.factor(dominant_topic), fill = count)) +
  geom_tile(color = "white") +
  scale_fill_gradient(low = "wheat", high = "steelblue") +
  labs(title = "Heatmap of Topics by interaction_time",
       x = "interaction_time", y = "Topic",
       fill = "Count") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))


## Visualization Option 3: line chart
topic_line <- with_topics %>%
  group_by(interaction_time, dominant_topic) %>%
  summarise(count = n(), .groups = "drop")

ggplot(topic_line, aes(x = interaction_time, y = count, color = as.factor(dominant_topic), group = dominant_topic)) +
  geom_line() +
  geom_point() +
  labs(
    title = "Topic Frequency Over interaction_time",
    x = "interaction_time", y = "Count",
    color = "Topic"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))





#Looking at time of interaction vs topic

with_topics <- with_topics %>% rename("contact" = "Contact..Contact.Type.")
topic_trends <- with_topics %>%
  group_by(interaction_time, contact) %>%
  summarise(count = n()) %>%
  group_by(interaction_time) %>%
  mutate(prop = count / sum(count))

topic_trends <- topic_trends %>% filter(!is.na(contact))
topic_trends <- topic_trends %>% mutate (contact = as.factor(contact))

ggplot(topic_trends, aes(x = interaction_time, y = prop, fill = as.factor(contact))) +
  geom_area() +
  labs(title = "contact Over Interaction Time",
       x = "interaction_time", y = "Proportion",
       fill = "contact") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))

## Visualization Option 2: heatmap
topic_heatmap <- with_topics %>%
  group_by(interaction_time, contact) %>%
  summarise(count = n())

topic_heatmap <- topic_heatmap %>% filter(!is.na(dominant_topic))
topic_heatmap <- topic_heatmap %>% mutate(mo = as.factor(mo))

ggplot(topic_heatmap, aes(x = interaction_time, y = as.factor(contact), fill = count)) +
  geom_tile(color = "white") +
  scale_fill_gradient(low = "wheat", high = "steelblue") +
  labs(title = "Heatmap of contact by interaction_time",
       x = "interaction_time", y = "contact",
       fill = "Count") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))


## Visualization Option 3: line chart
topic_line <- with_topics %>%
  group_by(interaction_time, contact) %>%
  summarise(count = n(), .groups = "drop")

ggplot(topic_line, aes(x = interaction_time, y = count, color = as.factor(contact), group = contact)) +
  geom_line() +
  geom_point() +
  labs(
    title = "contact Frequency Over interaction_time",
    x = "interaction_time", y = "Count",
    color = "contact"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))




#Looking at contact type vs topic

## Visualization Option 3: line chart
topic_line <- with_topics %>%
  group_by(contact, dominant_topic) %>%
  summarise(count = n(), .groups = "drop")

ggplot(topic_line, aes(x = contact, y = count, color = as.factor(dominant_topic), group = dominant_topic)) +
  geom_line() +
  geom_point() +
  labs(
    title = "Topic Frequency Over contact type",
    x = "contact", y = "Count",
    color = "Topic"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))



##Patron type vs contact type
with_topics <- with_topics %>% rename("patron_type" = "Patrons..Patron.Type.") %>%
  rename("contact_type" = "Contact..Contact.Type.")


### Line chart

ggplot(with_topics, aes(x = patron_type, fill = as.factor(contact_type))) + 
  geom_bar() +
  labs(
    title = "Contact Type Frequency",
    x = "Patron Type",
    fill = "Contact Type"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))


###Proportions

patron_contact <- with_topics %>%
  group_by(patron_type, contact_type) %>%
  summarise(count = n()) %>%
  group_by(patron_type) %>%
  mutate(prop = count / sum(count))

ggplot(patron_contact, aes(x = patron_type, y = prop, fill = as.factor(contact_type))) +
  geom_bar(stat = "identity") +
  labs(
    title = "Contact Type Proportions by Patron Type",
    x = "Patron Type", y = "Proportion",
    fill = "Contact Type"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))


###Time vs Contact Type

with_topics <- with_topics %>% rename("Duration"= "Time..Total.Interaction.Time.")

with_topics$Duration <- factor(with_topics$Duration, levels = c("0-5 Minutes", "5-10 Minutes", "10-15 Minutes", "15+ Minutes"))

ggplot(with_topics, aes(fill = contact_type, x = Duration)) +
  
  geom_bar() +
  labs(
    title = "Duration by Contact Type",
    x = "Duration", y = "Count",
    fill = "Contact Type"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))


Duration_contact <- with_topics %>%
  group_by(Duration, contact_type) %>%
  summarise(count = n()) %>%
  group_by(Duration) %>%
  mutate(prop = count / sum(count))

ggplot(Duration_contact, aes(x = Duration, y = prop, fill = as.factor(contact_type))) +
  geom_bar(stat = "identity") +
  labs(
    title = "Contact Type Proportions by Duration",
    x = "Duration", y = "Proportion",
    fill = "Contact Type"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))


nonND <- with_topics %>% filter(patron_type == "Non-Notre Dame")
